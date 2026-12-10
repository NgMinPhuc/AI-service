"""Batch idempotent KB loader: parquet + .npy + SOURCES.tsv -> ParadeDB via COPY."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
import pyarrow.parquet as pq

from ai_service.application.knowledge.skill_mapper import (
    SkillMapper,
    SkillMappingReport,
    tier_to_int,
)
from ai_service.domain.errors import ValidationError
from ai_service.infrastructure.postgres.kb_repo import format_halfvec

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SourceMeta:
    source_id: str
    url: str
    license_spdx: str
    attribution: str


@dataclass(frozen=True)
class KbLoadStats:
    documents_loaded: int
    parents_loaded: int
    chunks_loaded: int
    elapsed_seconds: float
    skill_report: SkillMappingReport


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def verify_manifest_sha256(
    data_dir: Path,
    *,
    required_files: tuple[str, ...] = (
        "chunks.parquet",
        "parents.parquet",
        "emb_qwen3_0.6b_d512.npy",
    ),
) -> dict[str, Any]:
    """Verify sha256 checksums in `manifest.json` for required KB artifact files."""
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.exists():
        raise ValidationError(f"Missing manifest.json in {data_dir}")

    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    files_map: dict[str, str] = manifest.get("files", {})

    for filename in required_files:
        expected = files_map.get(filename)
        if not expected:
            raise ValidationError(f"manifest.json missing checksum for {filename}")
        target = data_dir / filename
        if not target.exists():
            raise ValidationError(f"Missing KB artifact file: {target}")
        actual = sha256_file(target)
        if actual != expected:
            raise ValidationError(
                f"SHA-256 mismatch for {filename}: expected {expected}, got {actual}"
            )
    return manifest


def load_sources_tsv(sources_path: Path) -> dict[str, SourceMeta]:
    """Parse docs/data/SOURCES.tsv into a map of source_id -> SourceMeta."""
    if not sources_path.exists():
        return {}
    sources: dict[str, SourceMeta] = {}
    with sources_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            source_id = (row.get("id") or "").strip()
            if not source_id:
                continue
            url = (row.get("url") or "").strip()
            license_spdx = (row.get("license_spdx") or "").strip()
            revision = (row.get("revision") or "").strip()
            note = (row.get("note") or "").strip()
            attr_parts = [p for p in (url, revision, note) if p and p != "-"]
            attribution = " | ".join(attr_parts)
            sources[source_id] = SourceMeta(
                source_id=source_id,
                url=url,
                license_spdx=license_spdx,
                attribution=attribution,
            )
    return sources


def load_kb_to_postgres(
    *,
    database_url: str,
    data_dir: Path,
    taxonomy_path: Path,
    sources_tsv: Path | None = None,
    batch_size: int = 5000,
    verify_checksum: bool = True,
    limit: int | None = None,
) -> KbLoadStats:
    """Load documents, parent_chunks, and chunks + 512d embeddings idempotently via COPY."""
    t0 = time.perf_counter()

    if verify_checksum:
        verify_manifest_sha256(data_dir)

    skill_mapper = SkillMapper.from_yaml(taxonomy_path)
    sources = load_sources_tsv(sources_tsv) if sources_tsv else {}
    skill_report = SkillMappingReport()

    chunks_path = data_dir / "chunks.parquet"
    parents_path = data_dir / "parents.parquet"
    emb_path = data_dir / "emb_qwen3_0.6b_d512.npy"

    embeddings = np.load(emb_path, mmap_mode="r")
    chunks_pf = pq.ParquetFile(chunks_path)
    parents_pf = pq.ParquetFile(parents_path)

    docs_seen: set[str] = set()
    parents_loaded = 0
    chunks_loaded = 0

    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            # Staging tables for fast idempotent COPY -> INSERT ON CONFLICT DO NOTHING
            cur.execute(
                """
                CREATE TEMP TABLE _stg_documents (
                    document_id TEXT,
                    title TEXT,
                    source_url TEXT,
                    license TEXT,
                    attribution TEXT,
                    content_hash TEXT,
                    hint_skill_ids TEXT[]
                ) ON COMMIT DROP
                """
            )
            cur.execute(
                """
                CREATE TEMP TABLE _stg_parents (
                    parent_id TEXT,
                    document_id TEXT,
                    heading_path TEXT,
                    text TEXT,
                    token_count INTEGER
                ) ON COMMIT DROP
                """
            )
            cur.execute(
                """
                CREATE TEMP TABLE _stg_chunks (
                    chunk_id TEXT,
                    document_id TEXT,
                    parent_id TEXT,
                    index_text TEXT,
                    heading_path TEXT,
                    skills TEXT[],
                    tier SMALLINT,
                    split TEXT,
                    license TEXT,
                    attribution TEXT,
                    embedding halfvec(512)
                ) ON COMMIT DROP
                """
            )

            # 1. Load parents & collect unique documents
            parent_doc_ids: set[str] = set()
            for batch in parents_pf.iter_batches(batch_size=batch_size):
                rows = batch.to_pylist()
                if limit is not None and parents_loaded >= limit:
                    break
                if limit is not None:
                    rows = rows[: max(0, limit - parents_loaded)]

                doc_rows: list[tuple[Any, ...]] = []
                parent_rows: list[tuple[Any, ...]] = []
                for row in rows:
                    source_id = str(row["source_id"])
                    if source_id not in docs_seen:
                        docs_seen.add(source_id)
                        meta = sources.get(source_id)
                        doc_rows.append(
                            (
                                source_id,
                                source_id,
                                meta.url if meta else "",
                                meta.license_spdx if meta else "",
                                meta.attribution if meta else "",
                                hashlib.sha256(source_id.encode("utf-8")).hexdigest(),
                                [],
                            )
                        )
                    parent_doc_ids.add(source_id)
                    parent_rows.append(
                        (
                            str(row["parent_id"]),
                            source_id,
                            str(row.get("heading_path") or ""),
                            str(row.get("text") or ""),
                            int(row.get("n_tokens") or 0),
                        )
                    )

                if doc_rows:
                    with cur.copy(
                        "COPY _stg_documents (document_id, title, source_url, license, "
                        "attribution, content_hash, hint_skill_ids) FROM STDIN"
                    ) as copy:
                        for r in doc_rows:
                            copy.write_row(r)
                    cur.execute(
                        """
                        INSERT INTO documents (
                            document_id, title, source_url, license,
                            attribution, content_hash, hint_skill_ids
                        )
                        SELECT document_id, title, source_url, license,
                               attribution, content_hash, hint_skill_ids
                        FROM _stg_documents
                        ON CONFLICT (document_id) DO NOTHING
                        """
                    )
                    cur.execute("TRUNCATE _stg_documents")

                if parent_rows:
                    with cur.copy(
                        "COPY _stg_parents (parent_id, document_id, heading_path, text, "
                        "token_count) FROM STDIN"
                    ) as copy:
                        for r in parent_rows:
                            copy.write_row(r)
                    cur.execute(
                        """
                        INSERT INTO parent_chunks (
                            parent_id, document_id, heading_path, text, token_count
                        )
                        SELECT parent_id, document_id, heading_path, text, token_count
                        FROM _stg_parents
                        ON CONFLICT (parent_id) DO NOTHING
                        """
                    )
                    cur.execute("TRUNCATE _stg_parents")
                    parents_loaded += len(parent_rows)

            # 2. Load chunks + embeddings
            global_idx = 0
            for batch in chunks_pf.iter_batches(batch_size=batch_size):
                rows = batch.to_pylist()
                if limit is not None and chunks_loaded >= limit:
                    break
                if limit is not None:
                    rows = rows[: max(0, limit - chunks_loaded)]

                doc_rows = []
                chunk_rows: list[tuple[Any, ...]] = []
                for row in rows:
                    source_id = str(row["source_id"])
                    if source_id not in docs_seen:
                        docs_seen.add(source_id)
                        meta = sources.get(source_id)
                        doc_rows.append(
                            (
                                source_id,
                                source_id,
                                meta.url if meta else "",
                                meta.license_spdx if meta else str(row.get("license") or ""),
                                meta.attribution if meta else "",
                                hashlib.sha256(source_id.encode("utf-8")).hexdigest(),
                                [],
                            )
                        )

                    tier_int = tier_to_int(row["tier"])
                    skills = skill_mapper.map_chunk_skills(
                        skill=row.get("skill"),
                        secondary_of=row.get("secondary_of"),
                        tier=tier_int,
                        report=skill_report,
                    )
                    heading = str(row.get("heading_path") or "")
                    text = str(row.get("text") or "")
                    index_text = f"{heading}\n\n{text}" if heading else text
                    meta = sources.get(source_id)
                    lic = str(row.get("license") or (meta.license_spdx if meta else ""))
                    attr = meta.attribution if meta else ""
                    vec = embeddings[global_idx].tolist()
                    global_idx += 1

                    parent_id_raw = row.get("parent_id")
                    parent_id = str(parent_id_raw) if parent_id_raw else None

                    chunk_rows.append(
                        (
                            str(row["chunk_id"]),
                            source_id,
                            parent_id,
                            index_text,
                            heading,
                            list(skills),
                            tier_int,
                            str(row.get("split") or "train"),
                            lic,
                            attr,
                            format_halfvec(vec),
                        )
                    )

                # Validate tier B skill mapping before inserting batch
                skill_mapper.validate_report(skill_report)

                if doc_rows:
                    with cur.copy(
                        "COPY _stg_documents (document_id, title, source_url, license, "
                        "attribution, content_hash, hint_skill_ids) FROM STDIN"
                    ) as copy:
                        for r in doc_rows:
                            copy.write_row(r)
                    cur.execute(
                        """
                        INSERT INTO documents (
                            document_id, title, source_url, license,
                            attribution, content_hash, hint_skill_ids
                        )
                        SELECT document_id, title, source_url, license,
                               attribution, content_hash, hint_skill_ids
                        FROM _stg_documents
                        ON CONFLICT (document_id) DO NOTHING
                        """
                    )
                    cur.execute("TRUNCATE _stg_documents")

                if chunk_rows:
                    with cur.copy(
                        "COPY _stg_chunks (chunk_id, document_id, parent_id, index_text, "
                        "heading_path, skills, tier, split, license, attribution, embedding) "
                        "FROM STDIN"
                    ) as copy:
                        for r in chunk_rows:
                            copy.write_row(r)
                    cur.execute(
                        """
                        INSERT INTO chunks (
                            chunk_id, document_id, parent_id, index_text, heading_path,
                            skills, tier, split, license, attribution, embedding
                        )
                        SELECT chunk_id, document_id, parent_id, index_text, heading_path,
                               skills, tier, split, license, attribution, embedding
                        FROM _stg_chunks
                        ON CONFLICT (chunk_id) DO NOTHING
                        """
                    )
                    cur.execute("TRUNCATE _stg_chunks")
                    chunks_loaded += len(chunk_rows)

        conn.commit()

    elapsed = time.perf_counter() - t0
    logger.info(
        "kb_load_complete",
        extra={
            "documents": len(docs_seen),
            "parents": parents_loaded,
            "chunks": chunks_loaded,
            "elapsed_seconds": round(elapsed, 2),
        },
    )
    return KbLoadStats(
        documents_loaded=len(docs_seen),
        parents_loaded=parents_loaded,
        chunks_loaded=chunks_loaded,
        elapsed_seconds=elapsed,
        skill_report=skill_report,
    )
