"""Retrieval service for finding relevant document chunks in extracted text files."""

import logging
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from app.config.settings import settings
from app.services.document_service import PAGE_END
from app.services.embedding_service import EmbeddingService

logger = logging.getLogger(__name__)

STOP_WORDS = {"what", "is", "explain", "tell", "about", "the", "a", "an"}
RANKING_METHODS = ("semantic", "keyword", "hybrid", "bm25", "rrf")

# Standard published defaults, deliberately not tuned on the evaluation questions.
BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60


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
    return [chunk for _, chunk in split_with_offsets(text.strip(), size, overlap)]


def split_with_offsets(text: str, size: int = 400, overlap: int = 100) -> list[tuple[int, str]]:
    """Split stripped text into overlapping chunks, each with its position in the text."""
    if len(text) <= size:
        return [(0, text)]

    chunks: list[tuple[int, str]] = []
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

        segment = text[start:end]
        chunk = segment.strip()
        if chunk:
            chunks.append((start + len(segment) - len(segment.lstrip()), chunk))

        if end >= length:
            break
        start = max(end - overlap, end - size)

    return chunks


def clean_pages(raw_text: str) -> tuple[str, list[tuple[int, int, int]]]:
    """Clean a document's text and say where each page is in it.

    Returns the text and a (page number, start, end) entry per page with text.
    There are no entries when the text has no page markers.
    """
    if PAGE_END not in raw_text:
        return clean_text(raw_text), []

    raw_pages = raw_text.split(PAGE_END)
    text = clean_text("\n\n".join(raw_pages))
    # Cleaning only changes whitespace, so counting the other characters finds each page.
    positions = [index for index, char in enumerate(text) if not char.isspace()]
    pages = []
    first = 0
    for number, page in enumerate(raw_pages, start=1):
        size = sum(not char.isspace() for char in page)
        if size:
            pages.append((number, positions[first], positions[first + size - 1] + 1))
            first += size
    return text, pages


def page_of(start: int, length: int, pages: list[tuple[int, int, int]]) -> int | None:
    """Return the page holding most of a chunk, or None if pages are not known."""
    if not pages:
        return None
    return max(pages, key=lambda page: min(start + length, page[2]) - max(start, page[1]))[0]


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


def bm25_scores(query_tokens: list[str], documents: list[list[str]]) -> list[float]:
    """Score tokenized documents against a query with Okapi BM25.

    Rare query terms count more, repeated terms have diminishing returns, and
    long documents are not favoured just for containing more words.
    """
    if not documents:
        return []
    counts = [Counter(tokens) for tokens in documents]
    average_length = sum(len(tokens) for tokens in documents) / len(documents) or 1.0
    scores = [0.0] * len(documents)
    for term in set(query_tokens):
        frequency = sum(term in count for count in counts)
        idf = math.log(1 + (len(documents) - frequency + 0.5) / (frequency + 0.5))
        for index, count in enumerate(counts):
            if term in count:
                length_norm = 1 - BM25_B + BM25_B * len(documents[index]) / average_length
                scores[index] += idf * count[term] * (BM25_K1 + 1) / (count[term] + BM25_K1 * length_norm)
    return scores


def reciprocal_rank_fusion(rankings: list[list[int]], size: int) -> list[float]:
    """Combine rankings of item indexes into one score per item.

    Only positions are used, so scores on different scales need no weighting.
    An item missing from a ranking gets nothing from it.
    """
    scores = [0.0] * size
    for ranking in rankings:
        for rank, index in enumerate(ranking, start=1):
            scores[index] += 1 / (RRF_K + rank)
    return scores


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
            text, pages = clean_pages(txt_file.read_text(encoding="utf-8"))
            if not text:
                continue  # for example a scanned PDF, which has no text to search
            # Number chunks per document, so uploading another file never changes an ID.
            for index, (start, chunk) in enumerate(split_with_offsets(text)):
                chunks.append({
                    "source": txt_file.name,
                    "page": page_of(start, len(chunk), pages),
                    "chunk_id": f"chunk_{index}",
                    "content": chunk,
                })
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

    def _bm25_scores(self, question: str, chunks: list[dict[str, Any]]) -> list[float]:
        """Score each chunk against the question with BM25."""
        query_tokens = text_tokens(question, remove_stopwords=True) or text_tokens(question)
        return bm25_scores(query_tokens, [text_tokens(chunk["content"]) for chunk in chunks])

    def _rrf_scores(self, question: str, chunks: list[dict[str, Any]]) -> list[float]:
        """Fuse the semantic and BM25 rankings of every chunk."""
        rankings = []
        for scores in (self._semantic_scores(question, chunks), self._bm25_scores(question, chunks)):
            # A chunk scoring 0 or less matches nothing, so it has no rank to contribute.
            matching = [index for index, score in enumerate(scores) if score > 0]
            rankings.append(sorted(matching, key=lambda index: scores[index], reverse=True))
        return reciprocal_rank_fusion(rankings, len(chunks))

    def rank_chunks(self, question: str, method: str = "hybrid") -> list[dict[str, Any]]:
        """Return every chunk with its score, best first.

        Methods: "semantic", "keyword", "hybrid" (80% semantic, 20% keyword),
        "bm25", or "rrf" (semantic and BM25 combined by reciprocal rank fusion).
        Scores are only comparable within one method.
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
        elif method == "bm25":
            scores = self._bm25_scores(question, chunks)
        elif method == "rrf":
            scores = self._rrf_scores(question, chunks)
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
        """Return the top chunks, combining semantic and BM25 rankings.

        Each match has its embedding similarity, because fused scores only
        express rank. The overall similarity is the best-ranked chunk's. Both
        are 0 when embeddings are unavailable.
        """
        try:
            top_matches = self.rank_chunks(question, method="rrf")[:3]
            similarities = self._semantic_scores(question, top_matches) if top_matches else []
        except Exception:
            # Keep serving lexical results, but never degrade silently.
            logger.exception("Semantic scoring failed; falling back to BM25-only retrieval.")
            top_matches = self.rank_chunks(question, method="bm25")[:3]
            similarities = [0.0] * len(top_matches)

        for match, similarity in zip(top_matches, similarities):
            match["similarity"] = round(max(similarity, 0.0), 3)
            answer_text = truncate_answer(match["content"], max_chars=1200)
            match["content"] = format_answer(answer_text)

        best = top_matches[0]["similarity"] if top_matches else 0.0
        return {"matches": top_matches, "retrieval": "semantic", "similarity": best}

    def search_keyword(self, question: str) -> dict[str, list[dict[str, Any]]]:
        """Legacy keyword-only search (kept for compatibility)."""
        query_tokens = text_tokens(question, remove_stopwords=True)
        if not query_tokens:
            query_tokens = text_tokens(question)
        if not query_tokens:
            return {"matches": []}

        all_matches: list[dict[str, Any]] = []

        for chunk in self._load_chunks():
            chunk_tokens = text_tokens(chunk["content"], remove_stopwords=True)
            all_matches.append({**chunk, "score": score_chunk(query_tokens, chunk_tokens)})

        all_matches.sort(key=lambda item: item["score"], reverse=True)

        top_matches = [match for match in all_matches if match["score"] >= 1][:3]
        if not top_matches and all_matches:
            top_matches = all_matches[:3]

        for match in top_matches:
            answer_text = truncate_answer(match["content"], max_chars=1200)
            match["content"] = format_answer(answer_text)

        return {"matches": top_matches}
