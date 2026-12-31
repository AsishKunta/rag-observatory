"""Tests for chunk grading and "I don't know" answers."""

import math
import unittest
from unittest import mock

from tests.helpers import fresh_embedding_service

fresh_embedding_service()  # makes the app imports below safe without the real model

from app.config.settings import settings  # noqa: E402
from app.services.grading_service import RELEVANCE_CUTOFF, GradingService  # noqa: E402
from app.services.llm_service import LLMService  # noqa: E402

POST = "app.services.llm_service.requests.post"
CHUNKS = [
    {"source": "a.txt", "chunk_id": "chunk_0", "similarity": 0.7, "content": "first"},
    {"source": "b.txt", "page": 2, "chunk_id": "chunk_4", "similarity": 0.6, "content": "second"},
]


def reply(*tokens):
    """Fake an Ollama response with (token, probability) candidates."""
    candidates = [{"token": token, "logprob": math.log(p)} for token, p in tokens]
    fake = mock.Mock(status_code=200)
    fake.json.return_value = {"response": "", "logprobs": [{"top_logprobs": candidates}]}
    return fake


class YesProbabilityTests(unittest.TestCase):
    def test_combines_spellings_and_ignores_other_tokens(self):
        with mock.patch(POST, return_value=reply(("Yes", 0.2), (" yes", 0.1), ("No", 0.3), ("The", 0.4))):
            self.assertAlmostEqual(LLMService().yes_probability("prompt"), 0.5)

    def test_unusable_responses_return_none(self):
        no_logprobs = mock.Mock(status_code=200)
        no_logprobs.json.return_value = {"response": "yes"}
        for response in (no_logprobs, reply(("Maybe", 0.9))):
            with mock.patch(POST, return_value=response):
                self.assertIsNone(LLMService().yes_probability("prompt"))


class GradingServiceTests(unittest.TestCase):
    def setUp(self):
        self.llm = mock.Mock()
        self.llm.is_available.return_value = True
        self.service = GradingService(self.llm)

    def test_keeps_only_chunks_at_or_above_the_cutoff(self):
        self.llm.yes_probability.side_effect = [RELEVANCE_CUTOFF, RELEVANCE_CUTOFF / 2]
        self.assertEqual(self.service.keep_relevant("question", CHUNKS), CHUNKS[:1])

    def test_returns_empty_list_when_nothing_is_relevant(self):
        self.llm.yes_probability.return_value = 0.0
        self.assertEqual(self.service.keep_relevant("question", CHUNKS), [])

    def test_returns_none_when_grading_is_impossible(self):
        self.llm.yes_probability.side_effect = [0.9, None]
        self.assertIsNone(self.service.keep_relevant("question", CHUNKS))
        self.llm.is_available.return_value = False
        self.assertIsNone(self.service.keep_relevant("question", CHUNKS))


try:
    import fastapi  # noqa: F401
except ImportError:
    fastapi = None


@unittest.skipUnless(fastapi, "FastAPI is not installed")
class AskEndpointTests(unittest.IsolatedAsyncioTestCase):
    async def ask(self, relevant, generated="An answer.", enabled=True):
        from app.api import ask
        from app.models.document import QuestionRequest

        found = {"matches": [dict(c) for c in CHUNKS], "similarity": 0.7}
        with (
            mock.patch.object(settings, "grading_enabled", enabled),
            mock.patch.object(ask.retrieval_service, "search_semantic", return_value=found),
            mock.patch.object(ask.grading_service, "keep_relevant", return_value=relevant),
            mock.patch.object(ask.ObservabilityService, "track_query") as self.track,
            mock.patch.object(ask.llm_service, "generate_answer", return_value=generated) as generate,
        ):
            return await ask.ask_question(QuestionRequest(question="question")), generate

    async def test_refuses_without_generating_when_nothing_is_relevant(self):
        answer, generate = await self.ask(relevant=[])
        self.assertTrue(answer.answer.startswith("I don't know"))
        self.assertEqual((answer.sources, answer.citations, answer.similarity), ([], [], 0.0))
        self.assertTrue(self.track.call_args.kwargs["refused"])
        self.assertEqual(self.track.call_args.kwargs["retrieved_chunks"], 2)
        generate.assert_not_called()

    async def test_does_not_grade_when_disabled(self):
        answer, generate = await self.ask(relevant=[], enabled=False)
        self.assertEqual(answer.answer, "An answer.")
        generate.assert_called_once_with("question", "first\n\nsecond")

    async def test_answers_from_relevant_chunks_only(self):
        answer, generate = await self.ask(relevant=CHUNKS[1:])
        generate.assert_called_once_with("question", "second")
        self.assertEqual(answer.sources, ["b.txt"])
        self.assertEqual([(c.document, c.page, c.chunk_id, c.score) for c in answer.citations],
                         [("b.txt", 2, "chunk_4", 0.6)])

    async def test_a_model_that_declines_is_tracked_as_a_refusal(self):
        for generated, refused in (("I don't have enough information to answer.", True), ("An answer.", False)):
            await self.ask(relevant=None, generated=generated, enabled=False)
            self.assertEqual(self.track.call_args.kwargs["refused"], refused)

    async def test_uses_every_chunk_when_grading_is_unavailable(self):
        answer, _ = await self.ask(relevant=None, generated=None)
        self.assertEqual(answer.answer, "first")
        self.assertEqual(answer.sources, ["a.txt", "b.txt"])


if __name__ == "__main__":
    unittest.main()
