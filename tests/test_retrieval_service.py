"""Tests for chunking and hybrid retrieval."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests.helpers import fresh_embedding_service

fresh_embedding_service()  # makes the app import below safe without the real model

from app.config.settings import settings  # noqa: E402
from app.services.retrieval_service import (  # noqa: E402
    RetrievalService,
    clean_pages,
    clean_text,
    page_of,
    split_into_chunks,
    split_with_offsets,
)

JAVA_DOC = (
    "Java manages memory with garbage collection. "
    "The garbage collection process reclaims memory from unreachable objects."
)
PYTHON_DOC = "A Python list is an ordered, mutable collection of items."


class SplitIntoChunksTests(unittest.TestCase):
    def test_short_text_is_a_single_chunk(self):
        self.assertEqual(split_into_chunks("short text"), ["short text"])

    def test_long_text_is_split_into_bounded_chunks(self):
        text = " ".join(f"Sentence number {i} is here." for i in range(80))
        chunks = split_into_chunks(text, size=400, overlap=100)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 400 for chunk in chunks))

    def test_chunks_cover_the_whole_text(self):
        text = " ".join(f"Sentence number {i} is here." for i in range(80))
        chunks = split_into_chunks(text, size=400, overlap=100)

        self.assertTrue(text.startswith(chunks[0]))
        self.assertTrue(text.endswith(chunks[-1]))


class PageTests(unittest.TestCase):
    def test_offsets_point_at_each_chunk(self):
        text = "  \n\n".join(f"Sentence number {i} is here." for i in range(80))
        for start, chunk in split_with_offsets(text):
            self.assertEqual(text[start:start + len(chunk)], chunk)

    def test_pages_are_located_and_blank_pages_still_count(self):
        text, pages = clean_pages("First  page\f \fThird page\f")
        self.assertEqual(text, clean_text("First  page\n\n \n\nThird page"))
        self.assertEqual([(number, text[start:end]) for number, start, end in pages],
                         [(1, "First page"), (3, "Third page")])

    def test_a_chunk_gets_the_page_holding_most_of_it(self):
        pages = [(1, 0, 100), (2, 102, 200)]
        self.assertEqual(page_of(0, 50, pages), 1)
        self.assertEqual(page_of(90, 60, pages), 2)
        self.assertEqual(page_of(40, 80, pages), 1)

    def test_text_without_markers_has_no_pages(self):
        text, pages = clean_pages("Plain text")
        self.assertEqual((text, pages, page_of(0, 5, pages)), ("Plain text", [], None))


class HybridRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        upload_dir = Path(self.tmp.name)
        self.processed = upload_dir / "processed"
        self.processed.mkdir()
        patcher = mock.patch.object(settings, "upload_dir", upload_dir)
        patcher.start()
        self.addCleanup(patcher.stop)

        fresh_embedding_service()
        self.service = RetrievalService()

    def add_document(self, name: str, text: str) -> None:
        (self.processed / name).write_text(text, encoding="utf-8")

    def test_returns_most_relevant_document_first(self):
        self.add_document("java.txt", JAVA_DOC)
        self.add_document("python.txt", PYTHON_DOC)

        result = self.service.search_semantic("How does Java garbage collection manage memory?")

        self.assertEqual(result["matches"][0]["source"], "java.txt")
        self.assertGreater(result["similarity"], 0.5)

    def test_matches_can_be_cited(self):
        self.add_document("python.txt", PYTHON_DOC)
        before = self.service.search_semantic("python list")["matches"][0]
        self.add_document("java.txt", JAVA_DOC)  # sorts first, which must not renumber python.txt
        result = self.service.search_semantic("python list")

        self.assertEqual(result["matches"][0]["chunk_id"], before["chunk_id"])
        self.assertEqual(result["matches"][0]["similarity"], result["similarity"])
        self.assertTrue(all(0 <= match["similarity"] <= 1 for match in result["matches"]))

    def test_matches_have_pages_and_empty_documents_are_skipped(self):
        self.add_document("guide.txt", f"{PYTHON_DOC}\f{JAVA_DOC * 4}\f")
        self.add_document("scanned.txt", "\f\f")
        match = self.service.search_semantic("java garbage collection memory")["matches"][0]

        self.assertEqual((match["source"], match["page"]), ("guide.txt", 2))
        self.assertNotIn("scanned.txt", [chunk["source"] for chunk in self.service._load_chunks()])
        self.assertEqual(self.service.search_keyword("garbage")["matches"][0]["page"], 2)

    def test_semantic_scoring_survives_a_newly_uploaded_document(self):
        # Regression: after the first query cached the Java chunks, uploading a
        # second document produced a mixed cached/new embedding batch, which
        # crashed the cache and silently fell back to keyword-only scoring.
        self.add_document("java.txt", JAVA_DOC)
        self.service.search_semantic("java memory")

        self.add_document("python.txt", PYTHON_DOC)
        with self.assertNoLogs("app.services.retrieval_service", level="ERROR"):
            result = self.service.search_semantic("python list")

        self.assertEqual(result["matches"][0]["source"], "python.txt")

    def test_no_documents_returns_empty_result(self):
        result = self.service.search_semantic("anything at all")

        self.assertEqual(result["matches"], [])
        self.assertEqual(result["similarity"], 0.0)


if __name__ == "__main__":
    unittest.main()
