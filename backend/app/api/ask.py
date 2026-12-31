"""Question answering endpoint for engineering knowledge queries."""

from fastapi import APIRouter
from app.config.settings import settings
from app.models.document import AnswerResponse, QuestionRequest
from app.services.retrieval_service import RetrievalService
from app.services.llm_service import LLMService
from app.services.grading_service import REFUSAL_ANSWER, GradingService

router = APIRouter()
retrieval_service = RetrievalService()
llm_service = LLMService()
grading_service = GradingService(llm_service)

@router.post("/ask", response_model=AnswerResponse, tags=["ask"])
async def ask_question(payload: QuestionRequest):
    """Accept a question and return a generated answer grounded in retrieved context."""
    # Step 1: Retrieve relevant document chunks
    retrieval_results = retrieval_service.search_semantic(payload.question)
    matches = retrieval_results.get("matches", [])
    similarity = retrieval_results.get("similarity", 0.0)

    # Step 2 (optional): Keep only chunks that help answer the question. If grading isn't
    # possible (None), carry on with every chunk rather than refuse wrongly.
    if settings.grading_enabled and matches:
        relevant = grading_service.keep_relevant(payload.question, matches)
        if relevant == []:
            return AnswerResponse(answer=REFUSAL_ANSWER, sources=[], retrieval="semantic", similarity=0.0)
        matches = relevant or matches
    sources = list(dict.fromkeys(match["source"] for match in matches))

    # Step 3: Combine retrieved chunks into context for LLM
    context = "\n\n".join(match["content"] for match in matches) if matches else ""

    # Step 4: Generate answer using LLM with context
    retrieval_type = "semantic"
    answer = "No relevant content found."

    if context:
        generated_answer = llm_service.generate_answer(payload.question, context)
        if generated_answer:
            answer = generated_answer
            retrieval_type = "semantic+llm"
        else:
            # Fallback: use first retrieved chunk if LLM is unavailable
            answer = matches[0]["content"] if matches else "No relevant content found."
            retrieval_type = "semantic"

    return AnswerResponse(
        answer=answer,
        sources=sources,
        retrieval=retrieval_type,
        similarity=similarity,
    )
