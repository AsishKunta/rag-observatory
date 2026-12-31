"""Question answering endpoint for engineering knowledge queries."""

import logging
import time

from fastapi import APIRouter

from app.config.settings import settings
from app.models.document import QuestionRequest
from app.models.response import AskResponse, Source
from app.services.citation_service import CitationService
from app.services.grading_service import REFUSAL_ANSWER, GradingService, is_refusal
from app.services.llm_service import LLMService
from app.services.observability_service import ObservabilityService
from app.services.retrieval_service import RetrievalService

NO_CONTENT_ANSWER = "No relevant content found."

logger = logging.getLogger(__name__)

router = APIRouter()
retrieval_service = RetrievalService()
llm_service = LLMService()
grading_service = GradingService(llm_service)
citation_service = CitationService()


@router.post("/ask", response_model=AskResponse, tags=["ask"])
async def ask_question(payload: QuestionRequest) -> AskResponse:
    """Accept a question and return a grounded answer with citations."""
    started = time.perf_counter()
    response, retrieved = _answer(payload.question)
    latency_ms = int((time.perf_counter() - started) * 1000)

    logger.info("Answered in %d ms with %d citations (%s)", latency_ms, len(response.citations), response.retrieval)
    ObservabilityService.track_query(
        query=payload.question,
        retrieval_type=response.retrieval,
        retrieved_chunks=retrieved,
        similarity=response.similarity,
        latency_ms=latency_ms,
        answer_generated=response.answer != NO_CONTENT_ANSWER,
        citations=len(response.citations),
        refused=is_refusal(response.answer),
    )
    return response


def _answer(question: str) -> tuple[AskResponse, int]:
    """Answer a question, and say how many chunks were retrieved for it."""
    # Step 1: Retrieve relevant document chunks
    retrieval_results = retrieval_service.search_semantic(question)
    matches = retrieval_results.get("matches", [])
    similarity = retrieval_results.get("similarity", 0.0)
    retrieved = len(matches)

    # Step 2 (optional): Keep only chunks that help answer the question. If grading isn't
    # possible (None), carry on with every chunk rather than refuse wrongly.
    if settings.grading_enabled and matches:
        relevant = grading_service.keep_relevant(question, matches)
        if relevant == []:
            return AskResponse(answer=REFUSAL_ANSWER), retrieved
        matches = relevant or matches

    # Step 3: Cite the chunks the answer is based on
    sources = list(dict.fromkeys(match["source"] for match in matches))
    citations = citation_service.deduplicate_citations(citation_service.build_citations(matches))

    # Step 4: Generate an answer from the chunks
    retrieval_type = "semantic"
    answer = NO_CONTENT_ANSWER
    context = "\n\n".join(match["content"] for match in matches)
    if context:
        generated_answer = llm_service.generate_answer(question, context)
        if generated_answer:
            answer = generated_answer
            retrieval_type = "semantic+llm"
        else:
            # Fallback: use first retrieved chunk if LLM is unavailable
            answer = matches[0]["content"]

    response = AskResponse(
        answer=answer,
        sources=sources,
        citations=[Source(**citation.to_dict()) for citation in citations],
        retrieval=retrieval_type,
        similarity=similarity,
    )
    return response, retrieved
