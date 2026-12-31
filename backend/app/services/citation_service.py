"""Citation service for generating source attribution and managing citations."""

import logging
from typing import Any

logger = logging.getLogger(__name__)


class Citation:
    """Represents a source citation with document, page, chunk, and relevance metadata."""

    def __init__(self, document: str, page: int | None = None, chunk_id: str = "", score: float = 0.0):
        """Initialize a Citation object.

        Args:
            document: Filename of the source document
            page: Page number within the document, or None if not known
            chunk_id: Identifier of the chunk within the document (e.g., "chunk_18")
            score: Embedding similarity to the question (0.0 to 1.0)
        """
        self.document = document
        self.page = page
        self.chunk_id = chunk_id
        self.score = score

    def to_dict(self) -> dict[str, Any]:
        """Convert citation to dictionary format."""
        return {
            "document": self.document,
            "page": self.page,
            "chunk_id": self.chunk_id,
            "score": round(self.score, 3),
        }

    def __eq__(self, other: object) -> bool:
        """Check equality based on document, page, and chunk_id."""
        if not isinstance(other, Citation):
            return NotImplemented
        return (
            self.document == other.document
            and self.page == other.page
            and self.chunk_id == other.chunk_id
        )

    def __hash__(self) -> int:
        """Make Citation hashable for deduplication."""
        return hash((self.document, self.page, self.chunk_id))

    def __repr__(self) -> str:
        """String representation of Citation."""
        return f"Citation(document={self.document}, page={self.page}, chunk_id={self.chunk_id}, score={self.score:.3f})"


class CitationService:
    """Service for managing citations, deduplication, and source attribution."""

    @staticmethod
    def build_citations(retrieved_chunks: list[dict[str, Any]]) -> list[Citation]:
        """Build citations from retrieved chunks.

        Args:
            retrieved_chunks: List of chunk dicts with metadata:
                {
                    "source": "filename.txt",
                    "chunk_id": "chunk_12",
                    "similarity": 0.91,
                    "content": "..."
                }

        Returns:
            List of Citation objects sorted by score (descending)
        """
        citations: list[Citation] = []

        for chunk in retrieved_chunks:
            citation = Citation(
                document=chunk.get("document", chunk.get("source", "")),
                page=chunk.get("page"),
                chunk_id=chunk.get("chunk_id", ""),
                # A retrieved chunk's "score" is a rank-fusion score, not a 0 to 1 relevance.
                score=chunk.get("similarity", chunk.get("score", 0.0)),
            )
            citations.append(citation)

        # Sort by score descending
        citations.sort(key=lambda c: c.score, reverse=True)
        return citations

    @staticmethod
    def deduplicate_citations(citations: list[Citation]) -> list[Citation]:
        """Remove duplicate citations while preserving order and highest score.

        Args:
            citations: List of Citation objects (assumed sorted by score)

        Returns:
            Deduplicated list preserving insertion order and highest scores
        """
        seen: dict[tuple[str, int | None, str], Citation] = {}
        deduplicated: list[Citation] = []

        for citation in citations:
            key = (citation.document, citation.page, citation.chunk_id)
            if key not in seen:
                seen[key] = citation
                deduplicated.append(citation)
            else:
                # Keep the citation with higher score
                if citation.score > seen[key].score:
                    # Replace in-place to maintain order
                    idx = deduplicated.index(seen[key])
                    deduplicated[idx] = citation
                    seen[key] = citation

        return deduplicated

    @staticmethod
    def attach_metadata(answer: str, citations: list[Citation]) -> dict[str, Any]:
        """Attach citation metadata to an answer.

        Args:
            answer: The generated answer text
            citations: List of Citation objects

        Returns:
            Dict with answer and citations list
        """
        return {
            "answer": answer,
            "citations": [c.to_dict() for c in citations],
        }

    @staticmethod
    def extract_citation_metadata(chunks: list[dict[str, Any]]) -> dict[str, Any]:
        """Extract and organize citation metadata from chunks for logging/analysis.

        Args:
            chunks: List of retrieved chunks

        Returns:
            Dict with summary statistics
        """
        documents = set()
        pages = set()
        chunk_ids = []
        scores = []

        for chunk in chunks:
            doc = chunk.get("document", chunk.get("source", ""))
            if doc:
                documents.add(doc)

            page = chunk.get("page")
            if page:
                pages.add(page)

            chunk_id = chunk.get("chunk_id", "")
            if chunk_id:
                chunk_ids.append(chunk_id)

            score = chunk.get("similarity", chunk.get("score", 0.0))
            if score:
                scores.append(score)

        return {
            "total_chunks": len(chunks),
            "unique_documents": len(documents),
            "documents": sorted(documents),
            "unique_pages": len(pages),
            "pages": sorted(pages),
            "chunk_ids": chunk_ids,
            "avg_score": round(sum(scores) / len(scores), 3) if scores else 0.0,
            "max_score": round(max(scores), 3) if scores else 0.0,
            "min_score": round(min(scores), 3) if scores else 0.0,
        }
