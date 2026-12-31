"""Tests for query logging and metrics."""

import asyncio
import json

import pytest

from app.config.settings import settings
from app.services import observability_service
from app.services.observability_service import ObservabilityService


@pytest.fixture(autouse=True)
def log_file(tmp_path, monkeypatch):
    """Keep test queries out of the real log."""
    path = tmp_path / "logs" / "retrieval_logs.json"
    monkeypatch.setattr(observability_service, "RETRIEVAL_LOG_FILE", path)
    return path


def test_logs_are_kept_inside_the_backend_folder():
    assert settings.base_dir.name == "backend"
    assert observability_service.LOGS_DIR == settings.base_dir / "logs"


def test_metrics_are_zero_without_queries():
    metrics = ObservabilityService.get_metrics()
    assert metrics["total_queries"] == 0
    assert metrics["top_retrieval_method"] == "N/A"


def test_metrics_count_answers_refusals_and_failures_separately(log_file):
    track = ObservabilityService.track_query
    assert track("one", "semantic+llm", 3, similarity=0.8, latency_ms=100, answer_generated=True, citations=3)
    track("two", "semantic+llm", 3, similarity=0.6, latency_ms=300, answer_generated=True, citations=2, refused=True)
    track("three", "semantic", 0, latency_ms=200)

    metrics = ObservabilityService.get_metrics()
    assert (metrics["successful_answers"], metrics["refused_answers"], metrics["failed_answers"]) == (1, 1, 1)
    assert metrics["success_rate"] == 33.3
    assert metrics["avg_latency_ms"] == 200
    assert metrics["avg_similarity"] == 0.467
    assert metrics["top_retrieval_method"] == "semantic+llm"
    assert [json.loads(line)["query"] for line in log_file.read_text().splitlines()] == ["one", "two", "three"]


def test_malformed_lines_are_skipped(log_file):
    ObservabilityService.track_query("one", answer_generated=True)
    with log_file.open("a") as file:
        file.write("not json\n")
    assert ObservabilityService.get_metrics()["total_queries"] == 1


def test_a_log_that_cannot_be_written_does_not_raise(tmp_path, monkeypatch):
    (tmp_path / "file").write_text("")
    monkeypatch.setattr(observability_service, "RETRIEVAL_LOG_FILE", tmp_path / "file" / "log.json")
    assert ObservabilityService.track_query("one") is False


def test_metrics_endpoint():
    pytest.importorskip("fastapi")
    from app.api.metrics import get_metrics

    ObservabilityService.track_query("one", "semantic+llm", similarity=0.8, answer_generated=True)
    body = asyncio.run(get_metrics())
    assert (body.total_queries, body.avg_similarity, body.refused_answers) == (1, 0.8, 0)
