"""Grade retrieved chunks, so questions the documents can't answer are refused."""

import logging
from typing import Any, Optional

from app.services.llm_service import LLMService

logger = logging.getLogger(__name__)

REFUSAL_ANSWER = "I don't know. The uploaded documents don't appear to answer that."

# Lowest probability of "yes" that keeps a chunk. A small model is rarely sure
# that a passage answers a question, but is very sure when one does not, so the
# useful cutoff is far below 0.5. Chosen on eval/tuning_questions.json for
# llama3.2; choose it again if the model or prompt changes.
RELEVANCE_CUTOFF = 0.025

PROMPT = """Question: {question}

Passage:
{passage}

Does the passage state the answer to the question? A passage that is only about the same topic does not count. Reply with only yes or no."""

# The sentence the answering prompt tells the model to use, in part.
DECLINE_PHRASES = ("don't have enough information", "do not have enough information", "i don't know")


def is_refusal(answer: str) -> bool:
    """Whether an answer says the documents don't have the information."""
    return any(phrase in answer.lower().replace("\u2019", "'") for phrase in DECLINE_PHRASES)


class GradingService:
    def __init__(self, llm_service: LLMService):
        self.llm_service = llm_service

    def grade(self, question: str, chunks: list[dict[str, Any]]) -> Optional[list[float]]:
        """Return the probability that each chunk answers the question.

        Returns None if any chunk can't be graded, for example because Ollama
        is not running. That is not evidence that the chunks are irrelevant.
        """
        if not self.llm_service.is_available():
            return None
        grades = []
        for chunk in chunks:
            grade = self.llm_service.yes_probability(
                PROMPT.format(question=question, passage=chunk["content"])
            )
            if grade is None:
                logger.warning("Could not grade the retrieved chunks; continuing without grading.")
                return None
            grades.append(grade)
        return grades

    def keep_relevant(self, question: str, chunks: list[dict[str, Any]]) -> Optional[list[dict[str, Any]]]:
        """Return only the relevant chunks, or None if they can't be graded."""
        grades = self.grade(question, chunks)
        if grades is None:
            return None
        return [chunk for chunk, grade in zip(chunks, grades) if grade >= RELEVANCE_CUTOFF]
