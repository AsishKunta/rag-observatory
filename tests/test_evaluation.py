"""Tests for the evaluation metrics, the question set, and chunk ranking."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

from tests.helpers import fresh_embedding_service

fresh_embedding_service()  # makes the app imports below safe without the real model

from app.config.settings import settings  # noqa: E402
from app.services.retrieval_service import RetrievalService  # noqa: E402
from eval import evaluate as ev  # noqa: E402


class MetricTests(unittest.TestCase):
    def test_recall_counts_evidence_items_found_in_the_top_three(self):
        self.assertEqual(ev.recall_at_k([5, 6, 7, 1], [{7}]), 1.0)
        self.assertEqual(ev.recall_at_k([5, 6, 7, 1], [{1}]), 0.0)
        self.assertEqual(ev.recall_at_k([5, 6, 7, 1], [{5, 9}, {1}]), 0.5)

    def test_reciprocal_rank_uses_the_first_relevant_chunk(self):
        self.assertEqual(ev.reciprocal_rank([5, 6, 7], [{7}, {6}]), 0.5)
        self.assertEqual(ev.reciprocal_rank([5, 6, 7], [{8}]), 0.0)
        self.assertEqual(ev.reciprocal_rank(list(range(11)), [{10}]), 0.0)

    def test_percentile_uses_nearest_rank(self):
        self.assertEqual(ev.percentile(list(range(1, 101)), 0.95), 95)
        self.assertEqual(ev.percentile([3.0], 0.95), 3.0)


class RelevanceTests(unittest.TestCase):
    corpus = {"a.txt": "aaaa bbbb cccc dddd"}
    spans = [("a.txt", 0, 9), ("a.txt", 5, 14), ("a.txt", 15, 19), ("b.txt", 0, 19)]

    def test_requires_half_the_passage_from_the_same_document(self):
        item = [{"source": "a.txt", "passage": "bbbb cccc"}]
        self.assertEqual(ev.relevant_chunks(item, self.spans, self.corpus), {1})

    def test_higher_coverage_needs_more_of_the_passage(self):
        item = [{"source": "a.txt", "passage": "bbbb cccc dddd"}]  # chunk 1 holds 9 of its 14 characters
        self.assertEqual(ev.relevant_chunks(item, self.spans, self.corpus, 0.5), {1})
        self.assertEqual(ev.relevant_chunks(item, self.spans, self.corpus, 0.9), set())
        self.assertEqual(ev.recall_at_k([1], [set()]), 0.0)

    def test_alternatives_are_combined(self):
        item = [{"source": "a.txt", "passage": "aaaa"}, {"source": "a.txt", "passage": "dddd"}]
        self.assertEqual(ev.relevant_chunks(item, self.spans, self.corpus), {0, 2})

    def test_missing_passage_is_an_error(self):
        with self.assertRaises(ValueError):
            ev.relevant_chunks([{"source": "a.txt", "passage": "zzzz"}], self.spans, self.corpus)


class CorpusTestCase(unittest.TestCase):
    def use_corpus(self, corpus_dir: Path) -> RetrievalService:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        (Path(tmp.name) / "processed").symlink_to(corpus_dir, target_is_directory=True)
        patcher = mock.patch.object(settings, "upload_dir", Path(tmp.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        fresh_embedding_service()
        return RetrievalService()


class QuestionSetTests(CorpusTestCase):
    def test_question_set_is_valid(self):
        questions = ev.load_questions(ev.EVAL_DIR / "questions.json")
        corpus_dir = ev.EVAL_DIR / "corpus"
        chunks = self.use_corpus(corpus_dir)._load_chunks()
        corpus = {
            path.name: ev.squash(ev.clean_text(path.read_text(encoding="utf-8")))
            for path in corpus_dir.glob("*.txt")
        }

        ev.build_gold(questions, chunks, corpus)

        self.assertEqual(len(questions), 40)
        self.assertEqual(sum(not q["answerable"] for q in questions), 10)


class CorrectnessScoresTests(unittest.TestCase):
    def test_draft_scores_match_the_saved_answers(self):
        def load(name):
            return json.loads((ev.EVAL_DIR / "results" / name).read_text(encoding="utf-8"))

        scores = load("phase4-correctness.json")
        answers = {row["id"]: row for row in load("phase4.json")["questions"]}

        self.assertEqual({row["id"] for row in scores["questions"]}, set(answers))
        self.assertEqual(scores["counts"], Counter(row["score"] for row in scores["questions"]))
        for row in scores["questions"]:
            with self.subTest(row["id"]):
                answer = answers[row["id"]]
                self.assertEqual(row["answer"], answer["ungraded_answer"])
                self.assertEqual(row["score"] in {"wrongly refused", "correctly refused"}, answer["model_declined"])


class RankChunksTests(CorpusTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        (Path(tmp.name) / "java.txt").write_text("java memory", encoding="utf-8")
        (Path(tmp.name) / "python.txt").write_text("python list", encoding="utf-8")
        self.service = self.use_corpus(Path(tmp.name))

    def test_hybrid_is_80_percent_semantic_and_20_percent_keyword(self):
        def scores(method):
            return {c["source"]: c["score"] for c in self.service.rank_chunks("java memory", method)}

        semantic, keyword, hybrid = scores("semantic"), scores("keyword"), scores("hybrid")

        self.assertEqual(set(hybrid), {"java.txt", "python.txt"})
        for source, score in hybrid.items():
            self.assertAlmostEqual(score, 0.8 * semantic[source] + 0.2 * keyword[source])

    def test_embedding_errors_are_raised_but_search_falls_back(self):
        with mock.patch.object(self.service.embedding_service, "embed", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                self.service.rank_chunks("java memory", "hybrid")
            with self.assertLogs("app.services.retrieval_service", level="ERROR"):
                result = self.service.search_semantic("java memory")

        self.assertEqual(result["matches"][0]["source"], "java.txt")
        self.assertEqual(result["similarity"], 0.0)

    def test_search_uses_rank_fusion_and_reports_similarity(self):
        result = self.service.search_semantic("java memory")
        ranked = self.service.rank_chunks("java memory", "rrf")

        self.assertEqual([m["score"] for m in result["matches"]], [c["score"] for c in ranked])
        self.assertAlmostEqual(result["similarity"], 1.0)

    def test_bm25_and_rrf_rank_the_matching_document_first(self):
        for method in ("bm25", "rrf"):
            with self.subTest(method=method):
                ranked = self.service.rank_chunks("java memory", method)
                self.assertEqual(ranked[0]["source"], "java.txt")
                self.assertEqual(len(ranked), 2)

    def test_unknown_method_is_rejected(self):
        with self.assertRaises(ValueError):
            self.service.rank_chunks("java memory", "magic")


if __name__ == "__main__":
    unittest.main()
