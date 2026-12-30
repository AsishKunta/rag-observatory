"""Tests for BM25 scoring and reciprocal rank fusion."""

import math
import unittest

from tests.helpers import fresh_embedding_service

fresh_embedding_service()  # makes the app import below safe without the real model

from app.services.retrieval_service import bm25_scores, reciprocal_rank_fusion  # noqa: E402


class Bm25Tests(unittest.TestCase):
    def test_matches_a_hand_calculated_score(self):
        # One of two equal-length documents contains the term once, so the
        # length and frequency factors are both 1 and only the idf remains.
        scores = bm25_scores(["lock"], [["lock", "file"], ["page", "file"]])
        self.assertAlmostEqual(scores[0], math.log(1 + 1.5 / 1.5))
        self.assertEqual(scores[1], 0.0)

    def test_rare_terms_outweigh_common_ones(self):
        documents = [["own_gil", "x"], ["python", "x"], ["python", "y"], ["python", "z"]]
        scores = bm25_scores(["python", "own_gil"], documents)
        self.assertEqual(scores.index(max(scores)), 0)

    def test_shorter_document_wins_when_matches_are_equal(self):
        short, long = bm25_scores(["lock"], [["lock"], ["lock"] + ["filler"] * 20])
        self.assertGreater(short, long)

    def test_empty_inputs(self):
        self.assertEqual(bm25_scores(["lock"], []), [])
        self.assertEqual(bm25_scores(["lock"], [[]]), [0.0])


class ReciprocalRankFusionTests(unittest.TestCase):
    def test_sums_reciprocal_ranks(self):
        scores = reciprocal_rank_fusion([[0, 1], [1]], size=3)
        self.assertAlmostEqual(scores[0], 1 / 61)
        self.assertAlmostEqual(scores[1], 1 / 62 + 1 / 61)
        self.assertEqual(scores[2], 0.0)


if __name__ == "__main__":
    unittest.main()
