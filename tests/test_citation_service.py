"""Tests for citation service functionality."""

import pytest
from app.services.citation_service import Citation, CitationService


class TestCitation:
    """Test Citation class."""

    def test_citation_initialization(self):
        """Test Citation object initialization."""
        citation = Citation("file.pdf", page=2, chunk_id="chunk_5", score=0.92)
        assert citation.document == "file.pdf"
        assert citation.page == 2
        assert citation.chunk_id == "chunk_5"
        assert citation.score == 0.92

    def test_citation_to_dict(self):
        """Test Citation.to_dict() serialization."""
        citation = Citation("file.pdf", page=2, chunk_id="chunk_5", score=0.92)
        result = citation.to_dict()

        assert result == {
            "document": "file.pdf",
            "page": 2,
            "chunk_id": "chunk_5",
            "score": 0.92,
        }

    def test_citation_equality(self):
        """Test Citation equality comparison."""
        c1 = Citation("file.pdf", page=2, chunk_id="chunk_5", score=0.92)
        c2 = Citation("file.pdf", page=2, chunk_id="chunk_5", score=0.85)
        c3 = Citation("file.pdf", page=3, chunk_id="chunk_5", score=0.92)

        # Same document, page, chunk_id → equal (score doesn't matter)
        assert c1 == c2
        # Different page → not equal
        assert c1 != c3

    def test_citation_hashable(self):
        """Test Citation hashing for deduplication."""
        c1 = Citation("file.pdf", page=2, chunk_id="chunk_5", score=0.92)
        c2 = Citation("file.pdf", page=2, chunk_id="chunk_5", score=0.85)

        # Same hash → usable in sets
        citation_set = {c1, c2}
        assert len(citation_set) == 1

    def test_citation_repr(self):
        """Test Citation string representation."""
        citation = Citation("file.pdf", page=2, chunk_id="chunk_5", score=0.92)
        repr_str = repr(citation)

        assert "Citation" in repr_str
        assert "file.pdf" in repr_str
        assert "chunk_5" in repr_str


class TestCitationService:
    """Test CitationService class."""

    def test_build_citations_empty(self):
        """Test build_citations with empty chunk list."""
        citations = CitationService.build_citations([])
        assert citations == []

    def test_build_citations_single(self):
        """Test build_citations with single chunk."""
        chunks = [
            {
                "document": "file.pdf",
                "page": 1,
                "chunk_id": "chunk_0",
                "score": 0.91,
                "content": "Sample content",
            }
        ]
        citations = CitationService.build_citations(chunks)

        assert len(citations) == 1
        assert citations[0].document == "file.pdf"
        assert citations[0].page == 1
        assert citations[0].chunk_id == "chunk_0"
        assert citations[0].score == 0.91

    def test_build_citations_sorted_by_score(self):
        """Test that citations are sorted by score descending."""
        chunks = [
            {"document": "a.pdf", "page": 1, "chunk_id": "c1", "score": 0.7, "content": ""},
            {"document": "b.pdf", "page": 1, "chunk_id": "c2", "score": 0.9, "content": ""},
            {"document": "c.pdf", "page": 1, "chunk_id": "c3", "score": 0.8, "content": ""},
        ]
        citations = CitationService.build_citations(chunks)

        assert len(citations) == 3
        assert citations[0].score == 0.9
        assert citations[1].score == 0.8
        assert citations[2].score == 0.7

    def test_build_citations_missing_fields(self):
        """Test build_citations handles missing fields gracefully."""
        chunks = [
            {"content": "Sample content"},  # Missing all metadata
        ]
        citations = CitationService.build_citations(chunks)

        assert len(citations) == 1
        assert citations[0].document == ""
        assert citations[0].page is None
        assert citations[0].chunk_id == ""
        assert citations[0].score == 0.0

    def test_build_citations_from_retrieved_chunks(self):
        """Retrieved chunks are cited by embedding similarity, not rank-fusion score."""
        chunks = [{"source": "a.txt", "chunk_id": "chunk_3", "score": 0.03, "similarity": 0.8, "content": ""}]
        citation = CitationService.build_citations(chunks)[0]

        assert citation.to_dict() == {"document": "a.txt", "page": None, "chunk_id": "chunk_3", "score": 0.8}

    def test_deduplicate_citations_no_duplicates(self):
        """Test deduplicate_citations with no duplicates."""
        citations = [
            Citation("a.pdf", page=1, chunk_id="c1", score=0.9),
            Citation("b.pdf", page=1, chunk_id="c2", score=0.8),
            Citation("c.pdf", page=1, chunk_id="c3", score=0.7),
        ]
        result = CitationService.deduplicate_citations(citations)

        assert len(result) == 3
        assert result == citations

    def test_deduplicate_citations_with_duplicates(self):
        """Test deduplicate_citations removes duplicates."""
        citations = [
            Citation("a.pdf", page=1, chunk_id="c1", score=0.9),
            Citation("a.pdf", page=1, chunk_id="c1", score=0.85),  # Duplicate
            Citation("b.pdf", page=1, chunk_id="c2", score=0.8),
        ]
        result = CitationService.deduplicate_citations(citations)

        assert len(result) == 2
        assert result[0].document == "a.pdf"
        assert result[0].score == 0.9  # Keeps higher score

    def test_deduplicate_citations_keeps_highest_score(self):
        """Test that deduplication keeps the highest score."""
        citations = [
            Citation("a.pdf", page=1, chunk_id="c1", score=0.7),
            Citation("a.pdf", page=1, chunk_id="c1", score=0.95),  # Higher score
        ]
        result = CitationService.deduplicate_citations(citations)

        assert len(result) == 1
        assert result[0].score == 0.95

    def test_attach_metadata(self):
        """Test attach_metadata combines answer and citations."""
        answer = "This is an answer."
        citations = [
            Citation("a.pdf", page=1, chunk_id="c1", score=0.9),
            Citation("b.pdf", page=1, chunk_id="c2", score=0.8),
        ]
        result = CitationService.attach_metadata(answer, citations)

        assert result["answer"] == answer
        assert len(result["citations"]) == 2
        assert result["citations"][0]["document"] == "a.pdf"
        assert result["citations"][1]["document"] == "b.pdf"

    def test_attach_metadata_empty_citations(self):
        """Test attach_metadata with no citations."""
        answer = "No sources found."
        result = CitationService.attach_metadata(answer, [])

        assert result["answer"] == answer
        assert result["citations"] == []

    def test_extract_citation_metadata(self):
        """Test extract_citation_metadata summary statistics."""
        chunks = [
            {
                "document": "a.pdf",
                "page": 1,
                "chunk_id": "c1",
                "score": 0.9,
                "content": "",
            },
            {
                "document": "b.pdf",
                "page": 2,
                "chunk_id": "c2",
                "score": 0.8,
                "content": "",
            },
            {
                "document": "a.pdf",
                "page": 1,
                "chunk_id": "c3",
                "score": 0.7,
                "content": "",
            },
        ]
        result = CitationService.extract_citation_metadata(chunks)

        assert result["total_chunks"] == 3
        assert result["unique_documents"] == 2
        assert set(result["documents"]) == {"a.pdf", "b.pdf"}
        assert result["unique_pages"] == 2
        assert set(result["pages"]) == {1, 2}
        assert result["chunk_ids"] == ["c1", "c2", "c3"]
        assert result["avg_score"] == 0.8
        assert result["max_score"] == 0.9
        assert result["min_score"] == 0.7

    def test_extract_citation_metadata_empty(self):
        """Test extract_citation_metadata with empty chunks."""
        result = CitationService.extract_citation_metadata([])

        assert result["total_chunks"] == 0
        assert result["unique_documents"] == 0
        assert result["avg_score"] == 0.0


class TestIntegration:
    """Integration tests for complete citation workflow."""

    def test_full_citation_workflow(self):
        """Test complete workflow: build → deduplicate → attach."""
        chunks = [
            {
                "document": "a.pdf",
                "page": 1,
                "chunk_id": "c1",
                "score": 0.92,
                "content": "Content A",
            },
            {
                "document": "b.pdf",
                "page": 2,
                "chunk_id": "c2",
                "score": 0.88,
                "content": "Content B",
            },
            {
                "document": "a.pdf",
                "page": 1,
                "chunk_id": "c1",
                "score": 0.85,
                "content": "Content A duplicate",
            },
        ]

        # Build citations
        citations = CitationService.build_citations(chunks)
        assert len(citations) == 3

        # Deduplicate
        unique_citations = CitationService.deduplicate_citations(citations)
        assert len(unique_citations) == 2

        # Attach to answer
        answer = "Test answer"
        result = CitationService.attach_metadata(answer, unique_citations)

        assert result["answer"] == answer
        assert len(result["citations"]) == 2
        assert result["citations"][0]["document"] == "a.pdf"
        assert result["citations"][0]["score"] == 0.92
