"""Document chunker ported from docs/chunk/chunk_embed.py.

Splits Markdown/RST/AsciiDoc/HTML/XML/IPYNB/TXT documents into:
  - Child chunks of 150-600 tokens with hierarchical `heading_path`
  - Parent chunks of <= 1500 tokens grouped by top-2 heading levels
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ai_service.domain.models import Chunk, ParentChunk

MIN_TOK = 150
MAX_TOK = 600
PARENT_MAX_TOK = 1500

TokenCounter = Callable[[str], int]

_FENCE = re.compile(r"^\s*(```|~~~)")
_RST_ADORN = re.compile(r'^([=\-~^"\'`#*+_:.])\1{2,}\s*$')
_ADOC_DROP = re.compile(
    r"^(:[\w!-]+:.*|toc::\[\]|ifn?def::.*|ifeval::.*|endif::.*|"
    r'include::.*|\[\[[^\]]*\]\]|\[[\w#.,= "-]*\])\s*$'
)
_XML_SECT = re.compile(
    r"^(chapter|appendix|preface|part|article|reference|refentry|refsect[1-3]|refsection|sect[1-5]|section|simplesect|entry|book)$",
    re.I,
)
_XML_BLOCK = {
    "para",
    "p",
    "listitem",
    "row",
    "br",
    "example",
    "note",
    "tip",
    "warning",
    "term",
    "desc",
    "longdesc",
}
_XML_CODE = {"programlisting", "screen", "synopsis", "artwork", "sourcecode", "code"}


def default_token_count(text: str) -> int:
    """Fallback token estimator matching chunk_embed.py (len // 4, min 1)."""
    return max(1, len(text) // 4)


def _fence(line: str, fence: str | None) -> tuple[str | None, bool]:
    m = _FENCE.match(line)
    if not m:
        return fence, False
    return (None if fence == m.group(1) else (fence or m.group(1))), True


def parse_md(text: str) -> list[tuple[int, str, str]]:
    """Parse Markdown/MDX into (heading_level, title, body) sections."""
    if text.startswith("---"):
        m = re.match(r"^---\s*\n.*?\n---\s*\n", text, re.S)
        if m:
            text = text[m.end() :]
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"^\s*(import|export)\s.+$", "", text, flags=re.M)
    text = re.sub(r"\{%-?.*?-?%\}", "", text, flags=re.S)
    secs: list[tuple[int, str, str]] = []
    cur: list[str] = []
    lvl, title = 0, ""
    fence: str | None = None
    for line in text.split("\n"):
        fence, is_f = _fence(line, fence)
        if fence is None and not is_f:
            m = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
            s = re.match(r"^(=+|-+)\s*$", line)
            if m:
                secs.append((lvl, title, "\n".join(cur)))
                cur = []
                lvl, title = len(m.group(1)), m.group(2)
                continue
            if (
                s
                and cur
                and cur[-1].strip()
                and not re.match(r"^\s*([-*+>|]|\d+\.)", cur[-1])
            ):
                ttl = cur.pop()
                secs.append((lvl, title, "\n".join(cur)))
                cur = []
                lvl, title = (1 if s.group(1)[0] == "=" else 2), ttl
                continue
        cur.append(line)
    secs.append((lvl, title, "\n".join(cur)))
    return secs


def parse_rst(text: str) -> list[tuple[int, str, str]]:
    """Parse reStructuredText into (heading_level, title, body) sections."""
    lines = text.split("\n")
    secs: list[tuple[int, str, str]] = []
    cur: list[str] = []
    lvl, title = 0, ""
    styles: list[str] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        if (
            _RST_ADORN.match(ln)
            and i + 2 < len(lines)
            and lines[i + 1].strip()
            and _RST_ADORN.match(lines[i + 2])
            and lines[i + 2][0] == ln[0]
        ):
            style, ttl, i = "o" + ln[0], lines[i + 1].strip(), i + 3
        elif (
            i + 1 < len(lines)
            and ln.strip()
            and not ln.startswith(" ")
            and not _RST_ADORN.match(ln)
            and _RST_ADORN.match(lines[i + 1])
            and len(lines[i + 1].rstrip()) >= 0.6 * len(ln.rstrip())
        ):
            style, ttl, i = lines[i + 1][0], ln.strip(), i + 2
        else:
            if not re.match(r"^\.\. (_[^:]+:|\|[^|]+\|)", ln):
                cur.append(ln)
            i += 1
            continue
        if style not in styles:
            styles.append(style)
        secs.append((lvl, title, "\n".join(cur)))
        cur = []
        lvl, title = min(6, styles.index(style) + 1), ttl
    secs.append((lvl, title, "\n".join(cur)))
    return secs


def parse_adoc(text: str, *, block_delims: bool = True) -> list[tuple[int, str, str]]:
    """Parse AsciiDoc into (heading_level, title, body) sections."""
    secs: list[tuple[int, str, str]] = []
    cur: list[str] = []
    lvl, title = 0, ""
    block: str | None = None
    for line in text.split("\n"):
        d = re.match(r"^(-{4,}|\.{4,}|={4,}|`{3}.*)\s*$", line) if block_delims else None
        if d:
            key = d.group(1)[:3]
            block = None if block == key else (block or key)
            cur.append("```" if key in ("---", "...", "```") else "")
            continue
        if block is None:
            m = re.match(r"^(={1,6}|#{1,6})\s+(.+)$", line)
            if m:
                secs.append((lvl, title, "\n".join(cur)))
                cur = []
                lvl, title = len(m.group(1)), m.group(2)
                continue
            if _ADOC_DROP.match(line):
                continue
        cur.append(line)
    secs.append((lvl, title, "\n".join(cur)))
    return secs


def parse_rdoc(text: str) -> list[tuple[int, str, str]]:
    return parse_adoc(text, block_delims=False)


def parse_html(text: str) -> list[tuple[int, str, str]]:
    """Parse HTML into sections (uses BeautifulSoup if installed, else regex fallback)."""
    try:
        from bs4 import BeautifulSoup  # type: ignore[import-not-found]

        soup = BeautifulSoup(text, "html.parser")
        for tag in soup(["script", "style", "nav", "header", "footer", "noscript"]):
            tag.decompose()
        for h in soup.find_all(re.compile(r"^h[1-6]$")):
            h.replace_with("\n" + "#" * int(h.name[1]) + " " + h.get_text(" ", strip=True) + "\n")
        for pre in soup.find_all("pre"):
            pre.replace_with("\n```\n" + pre.get_text() + "\n```\n")
        s = re.sub(r"\n\s*\n+", "\n\n", soup.get_text("\n"))
        return parse_md(s)
    except ImportError:
        stripped = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", text, flags=re.I | re.S)
        stripped = re.sub(
            r"<h([1-6])[^>]*>(.*?)</h\1>",
            lambda m: (
                "\n" + "#" * int(m.group(1)) + " " + re.sub(r"<[^>]+>", "", m.group(2)) + "\n"
            ),
            stripped,
            flags=re.I | re.S,
        )
        stripped = re.sub(r"<[^>]+>", "\n", stripped)
        return parse_md(html.unescape(stripped))


def parse_xml(text: str) -> list[tuple[int, str, str]]:
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"<!DOCTYPE.*?(\]>|>)", "", text, flags=re.S)
    text = re.sub(r"<\?.*?\?>", "", text, flags=re.S)
    text = re.sub(r"<!\[CDATA\[(.*?)\]\]>", lambda m: html.escape(m.group(1)), text, flags=re.S)
    out: list[str] = []
    depth, pos = 0, 0
    for m in re.finditer(r"<(/?)([A-Za-z][\w:.-]*)([^>]*)>", text):
        out.append(text[pos : m.start()])
        pos = m.end()
        close, name, attrs = m.group(1), m.group(2).split(":")[-1].lower(), m.group(3)
        hashes = "#" * min(6, max(1, depth))
        if _XML_SECT.match(name):
            if close:
                depth = max(0, depth - 1)
            elif not attrs.rstrip().endswith("/"):
                depth += 1
                hashes = "#" * min(6, depth)
                a = re.search(r'\b(?:title|name)="([^"]+)"', attrs)
                if a:
                    out.append(f"\n{hashes} {a.group(1)}\n")
        elif name in ("title", "refname"):
            out.append("\n" if close else f"\n{hashes} ")
        elif name in _XML_CODE:
            out.append("\n```\n")
        elif name in _XML_BLOCK:
            out.append("\n")
    out.append(text[pos:])
    s = html.unescape("".join(out))
    s = re.sub(r"&[\w.-]+;", "", s)
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return parse_md(s)


def parse_ipynb(text: str) -> list[tuple[int, str, str]]:
    nb = json.loads(text)
    parts: list[str] = []
    for c in nb.get("cells", []):
        src = c.get("source", "")
        body = "".join(src) if isinstance(src, list) else str(src)
        parts.append(body if c.get("cell_type") == "markdown" else f"```python\n{body}\n```")
    return parse_md("\n\n".join(parts))


def parse_txt(text: str) -> list[tuple[int, str, str]]:
    return parse_rst(text) if re.search(r"\n[=\-~^*]{3,}\s*\n", text) else [(0, "", text)]


PARSERS: dict[str, Callable[[str], list[tuple[int, str, str]]]] = {
    ".md": parse_md,
    ".mdx": parse_md,
    ".markdown": parse_md,
    ".qmd": parse_md,
    ".rst": parse_rst,
    ".txt": parse_txt,
    ".adoc": parse_adoc,
    ".rdoc": parse_rdoc,
    ".html": parse_html,
    ".htm": parse_html,
    ".xml": parse_xml,
    ".sgml": parse_xml,
    ".ipynb": parse_ipynb,
}


def clean_title(s: str) -> str:
    s = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)
    s = re.sub(r"\{[#:][^}]*\}|<[^>]+>|[`*_]{1,2}", "", s)
    s = re.sub(r"\s+", " ", s).strip(" :#=-")
    return s[:120]


def split_paras(text: str) -> list[str]:
    paras: list[str] = []
    cur: list[str] = []
    fence: str | None = None
    for line in text.split("\n"):
        fence, _ = _fence(line, fence)
        if not line.strip() and fence is None:
            if cur:
                paras.append("\n".join(cur))
                cur = []
        else:
            cur.append(line)
    if cur:
        paras.append("\n".join(cur))
    return [p.strip("\n") for p in paras if re.search(r"\w", p)]


def hard_split(
    paragraph: str,
    n_tokens: int,
    *,
    max_tok: int = MAX_TOK,
    ntok: TokenCounter = default_token_count,
) -> list[tuple[str, int]]:
    if n_tokens <= max_tok:
        return [(paragraph, n_tokens)]
    lines = paragraph.split("\n")
    units, sep = (lines, "\n") if len(lines) >= 2 else (re.split(r"(?<=[.!?;])\s+", paragraph), " ")
    if len(units) == 1:
        step = max_tok * 4
        return [
            (paragraph[i : i + step], ntok(paragraph[i : i + step]))
            for i in range(0, len(paragraph), step)
        ]
    out: list[tuple[str, int]] = []
    buf: list[str] = []
    bn = 0
    for u in units:
        un = ntok(u)
        if un > max_tok:
            if buf:
                out.append((sep.join(buf), bn))
                buf, bn = [], 0
            out += hard_split(u, un, max_tok=max_tok, ntok=ntok)
            continue
        if buf and bn + un > max_tok:
            out.append((sep.join(buf), bn))
            buf, bn = [], 0
        buf.append(u)
        bn += un
    if buf:
        out.append((sep.join(buf), bn))
    return out


def hid(*parts: str) -> str:
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class ChunkMetadata:
    """Source metadata matching chunk_embed.py's row fields."""

    source_id: str
    skill: str
    tier: str = "B"
    secondary_of: str = ""
    split: str = "train"
    license_spdx: str = ""


def chunk_file_raw(
    meta: ChunkMetadata,
    rel: str,
    text: str,
    *,
    min_tok: int = MIN_TOK,
    max_tok: int = MAX_TOK,
    parent_max_tok: int = PARENT_MAX_TOK,
    ntok: TokenCounter = default_token_count,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Exact port of `chunk_file` from docs/chunk/chunk_embed.py."""
    path = Path(rel)
    parser = PARSERS.get(path.suffix.lower(), parse_md)
    secs = parser(text)
    stack: list[tuple[int, str]] = []
    units: list[tuple[str, str, str, str, int]] = []
    parents: dict[str, dict[str, Any]] = {}

    stem_parts = [
        clean_title(x.replace("_", " ").replace("-", " "))
        for x in Path(os.path.splitext(rel)[0]).parts[-2:]
    ]
    stem = " > ".join(x for x in stem_parts if x) or path.stem

    for lvl, title, body in secs:
        if lvl > 0 and clean_title(title):
            while stack and stack[-1][0] >= lvl:
                stack.pop()
            stack.append((lvl, clean_title(title)))
        titles = [t for _, t in stack] or [stem]
        hp = " > ".join([meta.skill] + titles) if meta.skill else " > ".join(titles)
        pid = hid(meta.source_id, rel, *titles[:2])
        par = parents.setdefault(
            pid,
            {
                "parent_id": pid,
                "source_id": meta.source_id,
                "file": rel,
                "heading_path": (
                    " > ".join([meta.skill] + titles[:2]) if meta.skill else " > ".join(titles[:2])
                ),
                "parts": [],
            },
        )
        paras = split_paras(body)
        if paras and titles != [stem]:
            par["parts"].append("#" * max(1, lvl) + " " + titles[-1])
        par["parts"] += paras
        for p in paras:
            for piece, n in hard_split(p, ntok(p), max_tok=max_tok, ntok=ntok):
                units.append((hp, titles[-1], pid, piece, n))

    chunks: list[dict[str, Any]] = []
    buf: dict[str, Any] | None = None

    def flush() -> None:
        if buf and buf["n"] > 0:
            chunks.append(buf)

    for hp, ttl, pid, piece, n in units:
        if buf and hp != buf["hp"] and buf["n"] >= min_tok:
            flush()
            buf = None
        extra = ""
        if buf and hp != buf["last_hp"]:
            extra = f"[{ttl}]\n"
        en = ntok(extra) if extra else 0
        if buf and buf["n"] + n + en > max_tok:
            flush()
            buf = None
            extra, en = "", 0
        if buf is None:
            buf = {"hp": hp, "pid": pid, "texts": [], "n": 0, "last_hp": hp}
        buf["texts"].append(extra + piece)
        buf["n"] += n + en
        buf["last_hp"] = hp
    flush()

    if (
        len(chunks) >= 2
        and chunks[-1]["n"] < min_tok
        and chunks[-2]["n"] + chunks[-1]["n"] + 4 <= max_tok
    ):
        last = chunks.pop()
        chunks[-1]["texts"].append(
            f"[{last['hp'].split(' > ')[-1]}]\n" + "\n\n".join(last["texts"])
        )
        chunks[-1]["n"] += last["n"] + 4

    rows: list[dict[str, Any]] = []
    for i, c in enumerate(chunks):
        body = "\n\n".join(c["texts"]).strip()
        if len(re.findall(r"\w+", body)) < 5:
            continue
        rows.append(
            {
                "chunk_id": hid(meta.source_id, rel, str(i)),
                "source_id": meta.source_id,
                "tier": meta.tier,
                "skill": meta.skill,
                "secondary_of": meta.secondary_of,
                "split": meta.split,
                "license": meta.license_spdx,
                "file": rel,
                "heading_path": c["hp"],
                "text": body,
                "n_tokens": c["n"],
                "parent_id": c["pid"],
                "short": c["n"] < min_tok,
            }
        )

    prow: list[dict[str, Any]] = []
    for parent_entry in parents.values():
        if not parent_entry["parts"]:
            continue
        txt: list[str] = []
        tot = 0
        for part in parent_entry["parts"]:
            k = ntok(part)
            if tot + k > parent_max_tok:
                break
            txt.append(part)
            tot += k
        prow.append(
            {k: v for k, v in parent_entry.items() if k != "parts"}
            | {"text": "\n\n".join(txt), "n_tokens": tot}
        )
    return rows, prow


class MarkdownDocumentChunker:
    """Domain-facing chunker producing `Chunk` and `ParentChunk` models."""

    def __init__(
        self,
        *,
        min_tok: int = MIN_TOK,
        max_tok: int = MAX_TOK,
        parent_max_tok: int = PARENT_MAX_TOK,
        ntok: TokenCounter = default_token_count,
    ) -> None:
        self._min_tok = min_tok
        self._max_tok = max_tok
        self._parent_max_tok = parent_max_tok
        self._ntok = ntok

    def chunk_markdown(
        self,
        *,
        document_id: str,
        title: str,
        content_markdown: str,
        skill_ids: tuple[str, ...],
        license_spdx: str,
        attribution: str,
    ) -> tuple[list[Chunk], list[ParentChunk]]:
        primary_skill = skill_ids[0] if skill_ids else ""
        rel = f"{title or document_id}.md"
        meta = ChunkMetadata(
            source_id=document_id,
            skill=primary_skill,
            license_spdx=license_spdx,
        )
        raw_chunks, raw_parents = chunk_file_raw(
            meta,
            rel,
            content_markdown,
            min_tok=self._min_tok,
            max_tok=self._max_tok,
            parent_max_tok=self._parent_max_tok,
            ntok=self._ntok,
        )
        valid_parent_ids = {p["parent_id"] for p in raw_parents}
        parents = [
            ParentChunk(
                parent_id=p["parent_id"],
                document_id=document_id,
                heading_path=p["heading_path"],
                text=p["text"],
                token_count=int(p["n_tokens"]),
            )
            for p in raw_parents
        ]
        chunks = [
            Chunk(
                chunk_id=r["chunk_id"],
                document_id=document_id,
                parent_id=r["parent_id"] if r["parent_id"] in valid_parent_ids else None,
                index_text=f"{r['heading_path']}\n\n{r['text']}",
                heading_path=r["heading_path"],
                skills=skill_ids,
                tier=1,
                split="train",
                license=license_spdx,
                attribution=attribution,
            )
            for r in raw_chunks
        ]
        return chunks, parents
