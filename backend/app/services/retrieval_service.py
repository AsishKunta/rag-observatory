"""Retrieval service for finding relevant document chunks in extracted text files."""

import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from app.config.settings import settings
from app.services.embedding_service import EmbeddingService

logger = logging.getLogger(__name__)

STOP_WORDS = {"what", "is", "explain", "tell", "about", "the", "a", "an"}
RANKING_METHODS = ("semantic", "keyword", "hybrid")


def normalize_text(text: str) -> str:
    """Normalize text for matching by lowercasing and removing punctuation."""
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    return " ".join(cleaned.split())


def text_tokens(text: str, remove_stopwords: bool = False) -> list[str]:
    """Convert normalized text into word tokens, optionally removing stop words."""
    tokens = normalize_text(text).split()
    if remove_stopwords:
        tokens = [token for token in tokens if token not in STOP_WORDS]
    return tokens


def clean_text(text: str) -> str:
    """Clean text while preserving paragraph breaks and sentence spacing."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{3,}", " ", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def format_answer(text: str) -> str:
    """Format the answer with sentence breaks and readable paragraphs."""
    text = text.strip()
    if not text:
        return text

    paragraphs = re.split(r"\n{2,}", text)
    formatted_paragraphs = []

    for paragraph in paragraphs:
        paragraph = paragraph.replace("\n", " ").strip()
        if not paragraph:
            continue
        sentences = re.split(r"(?<=[.!?])\s+", paragraph)
        formatted_paragraphs.append("\n".join(sentence.strip() for sentence in sentences if sentence.strip()))

    return "\n\n".join(formatted_paragraphs)


def split_into_chunks(text: str, size: int = 400, overlap: int = 100) -> list[str]:
    """Split text into overlapping chunks while preserving readability."""
    text = text.strip()
    if len(text) <= size:
        return [text]

    chunks: list[str] = []
    start = 0
    length = len(text)

    while start < length:
        end = min(start + size, length)
        if end < length:
            segment = text[start:end]
            sentence_break = max(
                segment.rfind('. '),
                segment.rfind('? '),
                segment.rfind('! '),
                segment.rfind('\n\n'),
            )
            if sentence_break >= size - 100:
                end = start + sentence_break + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= length:
            break
        start = max(end - overlap, end - size)

    return chunks


def truncate_answer(text: str, max_chars: int = 1200) -> str:
    """Truncate the answer at a sentence boundary while respecting a character limit."""
    if len(text) <= max_chars:
        return text

    truncated = text[:max_chars].rstrip()
    last_sentence = max(
        truncated.rfind('. '),
        truncated.rfind('? '),
        truncated.rfind('! '),
    )
    if last_sentence > max_chars - 200:
        return truncated[: last_sentence + 1].strip()

    return truncated.strip()


def score_chunk(query_tokens: list[str], chunk_tokens: list[str]) -> int:
    """Score a chunk by exact and partial query keyword overlap."""
    score = 0
    for query_token in query_tokens:
        for chunk_token in chunk_tokens:
            if query_token == chunk_token:
                score += 2
            elif query_token in chunk_token or chunk_token in query_token:
                score += 1
    return score


def cosine_similarity_score(query_embedding: list[float], chunk_embedding: list[float]) -> float:
    """Compute cosine similarity between query and chunk embeddings."""
    query_vec = np.array(query_embedding).reshape(1, -1)
    chunk_vec = np.array(chunk_embedding).reshape(1, -1)
    return float(cosine_similarity(query_vec, chunk_vec)[0][0])


class RetrievalService:
    def __init__(self):
        self.embedding_service = EmbeddingService()

    def search_documents(self, question: str) -> dict[str, Any]:
        """Search extracted text files and return the top matching text chunks (deprecated - use search_semantic)."""
        return self.search_semantic(question)

    def _load_chunks(self) -> list[dict[str, Any]]:
        """Read every processed document and split it into chunks."""
        processed_dir = Path(settings.upload_dir) / "processed"
        if not processed_dir.exists():
            return []

        chunks: list[dict[str, Any]] = []
        for txt_file in sorted(processed_dir.glob("*.txt")):
            cleaned_text = clean_text(txt_file.read_text(encoding="utf-8"))
            for chunk in split_into_chunks(cleaned_text, size=400, overlap=100):
                chunks.append({"source": txt_file.name, "content": chunk})
        return chunks

    def _keyword_scores(self, question: str, chunks: list[dict[str, Any]]) -> list[float]:
        """Score each chunk from 0 to 1 by keyword overlap with the question."""
        query_tokens = text_tokens(question, remove_stopwords=True) or text_tokens(question)
        return [
            min(score_chunk(query_tokens, text_tokens(chunk["content"], remove_stopwords=True)) / 10.0, 1.0)
            for chunk in chunks
        ]

    def _semantic_scores(self, question: str, chunks: list[dict[str, Any]]) -> list[float]:
        """Score each chunk by embedding similarity to the question."""
        query_embedding = self.embedding_service.embed([question])[0]
        chunk_embeddings = self.embedding_service.embed([chunk["content"] for chunk in chunks])
        return [cosine_similarity_score(query_embedding, embedding) for embedding in chunk_embeddings]

    def rank_chunks(self, question: str, method: str = "hybrid") -> list[dict[str, Any]]:
        """Return every chunk with its score, best first.

        Methods: "semantic", "keyword", or "hybrid" (80% semantic, 20% keyword).
        Embedding errors are raised, so an evaluation can never silently
        measure a fallback instead of the method it asked for.
        """
        if method not in RANKING_METHODS:
            raise ValueError(f"Unknown ranking method: {method}")
        if not text_tokens(question):
            return []
        chunks = self._load_chunks()
        if not chunks:
            return []

        if method == "semantic":
            scores = self._semantic_scores(question, chunks)
        elif method == "keyword":
            scores = self._keyword_scores(question, chunks)
        else:
            keyword_scores = self._keyword_scores(question, chunks)
            semantic_scores = self._semantic_scores(question, chunks)
            scores = [
                (0.8 * semantic) + (0.2 * keyword)
                for semantic, keyword in zip(semantic_scores, keyword_scores)
            ]

        ranked = [{**chunk, "score": score} for chunk, score in zip(chunks, scores)]
        ranked.sort(key=lambda item: item["score"], reverse=True)
        return ranked

    def search_semantic(self, question: str) -> dict[str, Any]:
        """Search documents using hybrid semantic + keyword retrieval."""
        try:
            ranked = self.rank_chunks(question, method="hybrid")
        except Exception:
            # Keep serving keyword results, but never degrade silently.
            logger.exception("Semantic scoring failed; falling back to keyword-only retrieval.")
            ranked = self.rank_chunks(question, method="keyword")

        top_matches = [match for match in ranked if match["score"] >= 0.1][:3] or ranked[:3]
        confidence = float(top_matches[0]["score"]) if top_matches else 0.0

        for match in top_matches:
            answer_text = truncate_answer(match["content"], max_chars=1200)
            match["content"] = format_answer(answer_text)

        return {"matches": top_matches, "retrieval": "semantic", "confidence": round(confidence, 3)}

    def search_keyword(self, question: str) -> dict[str, list[dict[str, Any]]]:
        """Legacy keyword-only search (kept for compatibility)."""
        processed_dir = Path(settings.upload_dir) / "processed"
        if not processed_dir.exists():
            return {"matches": []}

        query_tokens = text_tokens(question, remove_stopwords=True)
        if not query_tokens:
            query_tokens = text_tokens(question)
        if not query_tokens:
            return {"matches": []}

        all_matches: list[dict[str, Any]] = []

        for txt_file in sorted(processed_dir.glob("*.txt")):
            raw_text = txt_file.read_text(encoding="utf-8")
            cleaned_text = clean_text(raw_text)
            chunks = split_into_chunks(cleaned_text, size=400, overlap=100)

            for chunk in chunks:
                chunk_tokens = text_tokens(chunk, remove_stopwords=True)
                score = score_chunk(query_tokens, chunk_tokens)
                all_matches.append({
                    "score": score,
                    "source": txt_file.name,
                    "content": chunk,
                })

        all_matches.sort(key=lambda item: item["score"], reverse=True)

        top_matches = [match for match in all_matches if match["score"] >= 1][:3]
        if not top_matches and all_matches:
            top_matches = all_matches[:3]

        for match in top_matches:
            answer_text = truncate_answer(match["content"], max_chars=1200)
            match["content"] = format_answer(answer_text)

        return {"matches": top_matches}
