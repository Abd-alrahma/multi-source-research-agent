"""Offline unit tests for archive indexing and retrieval."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from archive import build_archive_index, chunk_text, search_archive


def _write_minimal_pdf(path: Path, pages: list[str]) -> None:
    """Create a valid minimal multi-page PDF containing simple ASCII text."""
    objects: list[bytes] = []

    # 1: Catalog, 2: Pages
    page_ids = []
    content_ids = []
    next_id = 4  # 3 is Font
    for _ in pages:
        page_ids.append(next_id)
        content_ids.append(next_id + 1)
        next_id += 2

    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>\nendobj\n".encode(
            "ascii"
        )
    )
    objects.append(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )

    for pid, cid, text in zip(page_ids, content_ids, pages):
        safe_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT\n/F1 12 Tf\n72 720 Td\n({safe_text}) Tj\nET\n".encode("ascii")
        objects.append(
            (
                f"{pid} 0 obj\n<< /Type /Page /Parent 2 0 R "
                f"/MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> "
                f"/Contents {cid} 0 R >>\nendobj\n"
            ).encode("ascii")
        )
        objects.append(
            (
                f"{cid} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
                + stream
                + b"endstream\nendobj\n"
            )
        )

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_start = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_start}\n%%EOF\n"
        ).encode("ascii")
    )
    path.write_bytes(bytes(pdf))


class TestArchive(unittest.TestCase):
    def test_chunk_text_respects_overlap_and_size(self) -> None:
        text = "A" * 2500
        chunks = chunk_text(text, chunk_size=1200, overlap=150)
        self.assertEqual(len(chunks), 3)
        self.assertEqual(len(chunks[0]), 1200)
        self.assertEqual(len(chunks[1]), 1200)
        self.assertEqual(len(chunks[2]), 400)

    def test_index_and_search_pdf_txt_md(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive_dir = root / "archive"
            archive_dir.mkdir()
            db_path = root / "data" / "archive.db"

            (archive_dir / "notes.md").write_text(
                "# LangGraph Notes\nLangGraph coordinates parallel branches with StateGraph.",
                encoding="utf-8",
            )
            (archive_dir / "guide.txt").write_text(
                "SQLite FTS5 uses BM25 ranking for fast local full-text search.",
                encoding="utf-8",
            )
            _write_minimal_pdf(
                archive_dir / "AI.pdf",
                [
                    "Introduction to machine learning systems.",
                    "Retrieval augmented generation combines search with synthesis.",
                ],
            )

            stats = build_archive_index(archive_dir, db_path)
            self.assertEqual(stats.files_indexed, 3)
            self.assertGreaterEqual(stats.chunks_indexed, 4)

            pdf_hits = search_archive("retrieval augmented generation", db_path, limit=3)
            self.assertTrue(pdf_hits)
            self.assertEqual(pdf_hits[0]["id"], "A1")
            self.assertEqual(pdf_hits[0]["filename"], "AI.pdf")
            self.assertEqual(pdf_hits[0]["page"], 2)

            txt_hits = search_archive("BM25 ranking", db_path, limit=3)
            self.assertTrue(txt_hits)
            self.assertEqual(txt_hits[0]["filename"], "guide.txt")
            self.assertIsNone(txt_hits[0]["page"])

    def test_empty_archive_returns_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive_dir = root / "archive"
            archive_dir.mkdir()
            db_path = root / "data" / "archive.db"

            stats = build_archive_index(archive_dir, db_path)
            self.assertEqual(stats.files_indexed, 0)
            self.assertEqual(stats.chunks_indexed, 0)
            self.assertEqual(search_archive("anything", db_path), [])

    def test_unrelated_query_returns_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive_dir = root / "archive"
            archive_dir.mkdir()
            db_path = root / "data" / "archive.db"

            (archive_dir / "doc.txt").write_text(
                "Python state graphs and local SQLite search.",
                encoding="utf-8",
            )
            build_archive_index(archive_dir, db_path)

            hits = search_archive("quantum banana spaceship", db_path, limit=3)
            self.assertEqual(hits, [])


if __name__ == "__main__":
    unittest.main()
