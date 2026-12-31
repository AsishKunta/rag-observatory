"""Tests for response schemas and ask endpoint."""

import pytest
from pydantic import ValidationError
from app.models.response import Source, AskResponse, AnswerResponse


class TestSourceSchema:
    """Test Source citation schema."""

    def test_source_initialization(self):
        """Test Source object initialization with all fields."""
        source = Source(
            document="java.pdf",
            page=2,
            chunk_id="chunk_12",
            score=0.91,
        )
        assert source.document == "java.pdf"
        assert source.page == 2
        assert source.chunk_id == "chunk_12"
        assert source.score == 0.91

    def test_source_default_values(self):
        """Test Source with default values."""
        source = Source(
            document="java.pdf",
            chunk_id="chunk_12",
        )
        assert source.document == "java.pdf"
        assert source.page is None  # Default
        assert source.chunk_id == "chunk_12"
        assert source.score == 0.0  # Default

    def test_source_serialization(self):
        """Test Source JSON serialization."""
        source = Source(
            document="java.pdf",
            page=2,
            chunk_id="chunk_12",
            score=0.91,
        )
        data = source.model_dump()

        assert data["document"] == "java.pdf"
        assert data["page"] == 2
        assert data["chunk_id"] == "chunk_12"
        assert data["score"] == 0.91

    def test_source_json_string(self):
        """Test Source JSON string serialization."""
        source = Source(
            document="java.pdf",
            page=2,
            chunk_id="chunk_12",
            score=0.91,
        )
        json_str = source.model_dump_json()

        assert "java.pdf" in json_str
        assert '"page":2' in json_str
        assert '"chunk_id":"chunk_12"' in json_str

    def test_source_validation_missing_document(self):
        """Test Source validation fails without document."""
        with pytest.raises(ValidationError):
            Source(chunk_id="chunk_12")

    def test_source_validation_missing_chunk_id(self):
        """Test Source validation fails without chunk_id."""
        with pytest.raises(ValidationError):
            Source(document="java.pdf")

    def test_source_score_precision(self):
        """Test Source score is stored with full precision."""
        source = Source(
            document="java.pdf",
            chunk_id="chunk_12",
            score=0.912345,
        )
        assert source.score == 0.912345


class TestAskResponseSchema:
    """Test AskResponse schema."""

    def test_ask_response_full(self):
        """Test AskResponse with all fields."""
        response = AskResponse(
            answer="Java is a language.",
            citations=[
                Source(document="a.pdf", chunk_id="c1", score=0.91),
                Source(document="b.pdf", chunk_id="c2", score=0.87),
            ],
            retrieval="semantic+llm",
            similarity=0.91,
        )
        assert response.answer == "Java is a language."
        assert len(response.citations) == 2
        assert response.retrieval == "semantic+llm"
        assert response.similarity == 0.91

    def test_ask_response_default_values(self):
        """Test AskResponse with default values."""
        response = AskResponse(answer="Test answer")

        assert response.answer == "Test answer"
        assert response.citations == []
        assert response.retrieval == "semantic"
        assert response.similarity == 0.0

    def test_ask_response_empty_citations(self):
        """Test AskResponse with empty citations list."""
        response = AskResponse(
            answer="No answer found.",
            citations=[],
        )
        assert response.citations == []

    def test_ask_response_serialization(self):
        """Test AskResponse JSON serialization."""
        response = AskResponse(
            answer="Java answer",
            citations=[Source(document="a.pdf", chunk_id="c1", score=0.91)],
            retrieval="semantic",
            similarity=0.85,
        )
        data = response.model_dump()

        assert data["answer"] == "Java answer"
        assert len(data["citations"]) == 1
        assert data["citations"][0]["document"] == "a.pdf"
        assert data["retrieval"] == "semantic"
        assert data["similarity"] == 0.85

    def test_ask_response_json_string(self):
        """Test AskResponse JSON string serialization."""
        response = AskResponse(
            answer="Java answer",
            citations=[Source(document="a.pdf", chunk_id="c1", score=0.91)],
            retrieval="semantic+llm",
            similarity=0.85,
        )
        json_str = response.model_dump_json()

        assert "Java answer" in json_str
        assert "a.pdf" in json_str
        assert '"score":0.91' in json_str
        assert "semantic+llm" in json_str

    def test_ask_response_multiple_citations(self):
        """Test AskResponse with multiple citations."""
        citations = [
            Source(document="doc1.pdf", page=1, chunk_id="c1", score=0.95),
            Source(document="doc2.pdf", page=2, chunk_id="c2", score=0.87),
            Source(document="doc3.pdf", page=1, chunk_id="c3", score=0.82),
        ]
        response = AskResponse(
            answer="Multi-source answer",
            citations=citations,
            retrieval="semantic+llm",
            similarity=0.92,
        )

        assert len(response.citations) == 3
        assert response.citations[0].score == 0.95
        assert response.citations[1].score == 0.87
        assert response.citations[2].score == 0.82

    def test_ask_response_validation_missing_answer(self):
        """Test AskResponse validation fails without answer."""
        with pytest.raises(ValidationError):
            AskResponse(citations=[])

    def test_ask_response_retrieval_types(self):
        """Test AskResponse with different retrieval types."""
        # semantic
        r1 = AskResponse(answer="Answer", retrieval="semantic")
        assert r1.retrieval == "semantic"

        # semantic+llm
        r2 = AskResponse(answer="Answer", retrieval="semantic+llm")
        assert r2.retrieval == "semantic+llm"

        # custom value (Pydantic allows any string)
        r3 = AskResponse(answer="Answer", retrieval="custom")
        assert r3.retrieval == "custom"


class TestAnswerResponseSchema:
    """Test legacy AnswerResponse schema for backward compatibility."""

    def test_answer_response_initialization(self):
        """Test AnswerResponse initialization."""
        response = AnswerResponse(
            answer="Test answer",
            sources=["doc1.pdf", "doc2.pdf"],
            retrieval="semantic",
            similarity=0.85,
        )
        assert response.answer == "Test answer"
        assert response.sources == ["doc1.pdf", "doc2.pdf"]
        assert response.retrieval == "semantic"
        assert response.similarity == 0.85

    def test_answer_response_defaults(self):
        """Test AnswerResponse default values."""
        response = AnswerResponse(answer="Answer")
        assert response.sources == []
        assert response.retrieval == "semantic"
        assert response.similarity == 0.0

    def test_answer_response_serialization(self):
        """Test AnswerResponse JSON serialization."""
        response = AnswerResponse(
            answer="Answer",
            sources=["a.pdf"],
            retrieval="semantic+llm",
            similarity=0.9,
        )
        data = response.model_dump()

        assert data["answer"] == "Answer"
        assert data["sources"] == ["a.pdf"]
        assert data["retrieval"] == "semantic+llm"
        assert data["similarity"] == 0.9


class TestCitationFlow:
    """Integration tests for citation in response flow."""

    def test_ask_response_with_citations_list(self):
        """Test complete AskResponse with citation objects."""
        sources = [
            Source(
                document="java.txt",
                page=1,
                chunk_id="chunk_10",
                score=0.91,
            ),
            Source(
                document="java_memory.txt",
                page=1,
                chunk_id="chunk_5",
                score=0.86,
            ),
        ]

        response = AskResponse(
            answer="Java is a general-purpose programming language designed to be object-oriented.",
            citations=sources,
            retrieval="semantic+llm",
            similarity=0.91,
        )

        # Validate structure
        assert len(response.citations) == 2
        assert response.citations[0].document == "java.txt"
        assert response.citations[1].document == "java_memory.txt"

        # Validate serialization
        data = response.model_dump()
        assert isinstance(data["citations"], list)
        assert len(data["citations"]) == 2
        assert all("document" in c for c in data["citations"])
        assert all("chunk_id" in c for c in data["citations"])
        assert all("score" in c for c in data["citations"])

    def test_ask_response_no_sources_scenario(self):
        """Test AskResponse when no relevant sources found."""
        response = AskResponse(
            answer="I don't have information about that in the uploaded documents.",
            citations=[],
            retrieval="semantic",
            similarity=0.0,
        )

        assert response.answer.startswith("I don't have")
        assert len(response.citations) == 0
        assert response.similarity == 0.0
