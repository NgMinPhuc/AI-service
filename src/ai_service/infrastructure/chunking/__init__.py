"""Shared document chunking ported from docs/chunk/chunk_embed.py."""

from ai_service.infrastructure.chunking.chunker import (
    MAX_TOK,
    MIN_TOK,
    PARENT_MAX_TOK,
    PARSERS,
    ChunkMetadata,
    MarkdownDocumentChunker,
    chunk_file_raw,
    clean_title,
    hard_split,
    hid,
    parse_md,
    split_paras,
)

__all__ = [
    "ChunkMetadata",
    "MAX_TOK",
    "MIN_TOK",
    "MarkdownDocumentChunker",
    "PARENT_MAX_TOK",
    "PARSERS",
    "chunk_file_raw",
    "clean_title",
    "hard_split",
    "hid",
    "parse_md",
    "split_paras",
]
