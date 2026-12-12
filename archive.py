"""Local document indexing and retrieval using SQLite FTS5 (with stdlib fallback)."""

from __future__ import annotations

import os
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}
DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 150

_ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "can", "may", "might", "this", "that", "these", "those", "it",
    "its", "what", "which", "who", "whom", "whose", "when", "where", "why",
    "how", "about", "into", "through", "during", "before", "after", "above",
    "below", "between", "under", "again", "further", "then", "once", "here",
    "there", "all", "any", "both", "each", "few", "more", "most", "other",
    "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than",
    "too", "very", "just", "also", "as", "if", "while",
    "في", "من", "على", "إلى", "عن", "مع", "هذا", "هذه", "ذلك", "تلك",
    "التي", "الذي", "ما", "ماذا", "كيف", "متى", "أين", "لماذا", "هل", "أو",
    "و", "ثم", "لكن", "بل", "إن", "أن", "كان", "كانت", "يكون", "هو", "هي",
}


@dataclass(frozen=True)
class IndexStats:
    """Summary of an archive indexing run."""

    files_indexed: int
    chunks_indexed: int
    fts5_enabled: bool
    db_path: Path


def supports_fts5() -> bool:
    """Return True if the local sqlite3 build supports FTS5."""
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE VIRTUAL TABLE _fts5_check USING fts5(content)")
        return True
    except sqlite3.OperationalError:
        return False
    finally:
        conn.close()


def normalize_for_search(text: str) -> str:
    """Normalize text for FTS indexing/matching while preserving display text separately."""
    normalized = _ARABIC_DIACRITICS_RE.sub("", text)
    normalized = (
        normalized.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ى", "ي")
        .replace("ة", "ه")
    )
    return normalized.lower()


def extract_query_tokens(query: str) -> list[str]:
    """Extract safe, meaningful search tokens from a user query."""
    normalized = normalize_for_search(query)
    raw_tokens = _TOKEN_RE.findall(normalized)
    seen: set[str] = set()
    meaningful: list[str] = []
    fallback: list[str] = []
    for tok in raw_tokens:
        if len(tok) < 2 or tok in seen:
            continue
        seen.add(tok)
        fallback.append(tok)
        if tok not in _STOPWORDS:
            meaningful.append(tok)
    return meaningful if meaningful else fallback


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping character chunks without crossing caller boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size.")
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    step = chunk_size - overlap
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start += step
    return chunks


def _extract_file_pages(file_path: Path) -> list[tuple[int | None, str]]:
    """Return list of (page_number_or_None, text) for a supported document."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        pages: list[tuple[int | None, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((idx, text))
        return pages
    if suffix in {".txt", ".md"}:
        text = file_path.read_text(encoding="utf-8", errors="replace").strip()
        return [(None, text)] if text else []
    return []


def build_archive_index(
    archive_dir: Path,
    db_path: Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> IndexStats:
    """Index all supported documents in archive_dir into db_path atomically."""
    archive_dir = Path(archive_dir)
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = db_path.with_suffix(db_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    use_fts5 = supports_fts5()
    files_indexed = 0
    chunks_indexed = 0

    conn = sqlite3.connect(str(tmp_path))
    try:
        if use_fts5:
            conn.execute(
                """
                CREATE VIRTUAL TABLE chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    filename UNINDEXED,
                    page UNINDEXED,
                    text UNINDEXED,
                    search_text
                )
                """
            )
        else:
            conn.execute(
                """
                CREATE TABLE chunks_plain (
                    chunk_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    page INTEGER,
                    text TEXT NOT NULL,
                    search_text TEXT NOT NULL
                )
                """
            )

        if archive_dir.exists():
            files = sorted(
                p for p in archive_dir.iterdir()
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
            )
            for file_path in files:
                pages = _extract_file_pages(file_path)
                if not pages:
                    continue
                files_indexed += 1
                for page_num, page_text in pages:
                    for idx, piece in enumerate(
                        chunk_text(page_text, chunk_size=chunk_size, overlap=overlap),
                        start=1,
                    ):
                        page_tag = f"p{page_num}" if page_num is not None else "p0"
                        chunk_id = f"{file_path.name}:{page_tag}:c{idx}"
                        search_piece = normalize_for_search(piece)
                        if use_fts5:
                            conn.execute(
                                """
                                INSERT INTO chunks_fts (chunk_id, filename, page, text, search_text)
                                VALUES (?, ?, ?, ?, ?)
                                """,
                                (chunk_id, file_path.name, page_num, piece, search_piece),
                            )
                        else:
                            conn.execute(
                                """
                                INSERT INTO chunks_plain (chunk_id, filename, page, text, search_text)
                                VALUES (?, ?, ?, ?, ?)
                                """,
                                (chunk_id, file_path.name, page_num, piece, search_piece),
                            )
                        chunks_indexed += 1

        conn.commit()
    except Exception:
        conn.close()
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    else:
        conn.close()

    os.replace(tmp_path, db_path)
    return IndexStats(
        files_indexed=files_indexed,
        chunks_indexed=chunks_indexed,
        fts5_enabled=use_fts5,
        db_path=db_path,
    )


def _format_fts_or_query(tokens: list[str]) -> str:
    escaped = ['"' + tok.replace('"', '""') + '"' for tok in tokens]
    return " OR ".join(escaped)


def _has_meaningful_match(tokens: list[str], search_text: str) -> int:
    """Count how many distinct query tokens appear as whole words in search_text."""
    if not tokens:
        return 0
    doc_tokens = set(_TOKEN_RE.findall(search_text))
    return sum(1 for tok in tokens if tok in doc_tokens)


def search_archive(
    query: str,
    db_path: Path,
    limit: int = 3,
) -> list[dict]:
    """Search the prebuilt archive SQLite index and return normalized archive items."""
    db_path = Path(db_path)
    if not db_path.exists() or limit <= 0:
        return []

    tokens = extract_query_tokens(query)
    if not tokens:
        return []

    conn = sqlite3.connect(str(db_path))
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

        candidates: list[tuple[str, str, int | None, str, str]] = []
        if "chunks_fts" in tables:
            fts_expr = _format_fts_or_query(tokens)
            # Fetch a slightly larger candidate pool, then filter weak matches cleanly.
            rows = conn.execute(
                """
                SELECT chunk_id, filename, page, text, search_text
                FROM chunks_fts
                WHERE chunks_fts MATCH ?
                ORDER BY bm25(chunks_fts) ASC
                LIMIT ?
                """,
                (fts_expr, limit * 3),
            ).fetchall()
            candidates = rows
        elif "chunks_plain" in tables:
            rows = conn.execute(
                "SELECT chunk_id, filename, page, text, search_text FROM chunks_plain"
            ).fetchall()
            scored: list[tuple[int, tuple[str, str, int | None, str, str]]] = []
            for row in rows:
                matches = _has_meaningful_match(tokens, row[4])
                if matches > 0:
                    scored.append((matches, row))
            scored.sort(key=lambda pair: pair[0], reverse=True)
            candidates = [pair[1] for pair in scored[: limit * 3]]
        else:
            return []

        results: list[dict] = []
        for chunk_id, filename, page, text, search_text in candidates:
            if _has_meaningful_match(tokens, search_text) == 0:
                continue
            page_val = int(page) if page is not None else None
            results.append(
                {
                    "id": f"A{len(results) + 1}",
                    "source": "archive",
                    "filename": filename,
                    "page": page_val,
                    "chunk_id": chunk_id,
                    "text": text,
                }
            )
            if len(results) >= limit:
                break
        return results
    finally:
        conn.close()
