"""Tests for Ollama availability checks in LLMService."""

import unittest
from unittest import mock

import requests

import tests  # noqa: F401  (puts backend/ on the import path)
from app.services.llm_service import LLMService

GET = "app.services.llm_service.requests.get"
POST = "app.services.llm_service.requests.post"


def response(status_code=200, body=None):
    fake = mock.Mock(status_code=status_code)
    fake.json.return_value = body or {}
    return fake


class OllamaAvailabilityTests(unittest.TestCase):
    def setUp(self):
        self.service = LLMService()

    def test_answers_once_ollama_starts_after_a_failed_check(self):
        # Regression: the first failure used to be cached until restart.
        with (
            mock.patch(GET, side_effect=[requests.ConnectionError(), response()]),
            mock.patch(POST, return_value=response(body={"response": "An answer."})) as post,
        ):
            self.assertIsNone(self.service.generate_answer("question", "context"))
            post.assert_not_called()
            self.assertEqual(self.service.generate_answer("question", "context"), "An answer.")

    def test_notices_when_ollama_stops(self):
        with mock.patch(GET, side_effect=[response(), requests.ConnectionError()]):
            self.assertTrue(self.service.is_available())
            self.assertFalse(self.service.is_available())

    def test_timeout_and_error_status_count_as_unavailable(self):
        with mock.patch(GET, side_effect=[requests.Timeout(), response(status_code=500)]):
            self.assertFalse(self.service.is_available())
            self.assertFalse(self.service.is_available())


if __name__ == "__main__":
    unittest.main()
