"""Unit tests for Cross-Encoder reranking (no model download required)."""

import unittest

from reranker import rerank_results


class FakeReranker:
    def __init__(self, scores):
        self.scores = scores
        self.received_pairs = None
        self.kwargs = None

    def predict(self, pairs, **kwargs):
        self.received_pairs = pairs
        self.kwargs = kwargs
        return self.scores


def candidate(chunk_id, text, rrf_score):
    return {
        "chunk": {"chunk_id": chunk_id, "filename": "policies.txt", "text": text},
        "rrf_score": rrf_score,
        "dense": {"rank": 1, "score": 0.7},
        "sparse": {"rank": 2, "score": 3.1},
    }


class RerankerTests(unittest.TestCase):
    def setUp(self):
        self.candidates = [
            candidate("c1", "Annual leave is 20 days.", 0.04),
            candidate("c2", "Remote work is permitted.", 0.03),
            candidate("c3", "Annual leave requests need approval.", 0.02),
        ]

    def test_sorts_by_cross_encoder_score_descending(self):
        model = FakeReranker([0.2, 0.9, 0.6])
        results = rerank_results("What is the leave policy?", self.candidates, model)
        self.assertEqual([x["chunk"]["chunk_id"] for x in results], ["c2", "c3", "c1"])
        self.assertEqual([x["reranker_rank"] for x in results], [1, 2, 3])

    def test_builds_query_document_pairs(self):
        model = FakeReranker([0.2, 0.9, 0.6])
        rerank_results("  leave policy  ", self.candidates, model)
        self.assertEqual(model.received_pairs, [
            ["leave policy", "Annual leave is 20 days."],
            ["leave policy", "Remote work is permitted."],
            ["leave policy", "Annual leave requests need approval."],
        ])
        self.assertEqual(model.kwargs["batch_size"], 16)

    def test_preserves_retrieval_metadata(self):
        model = FakeReranker([0.2, 0.9, 0.6])
        best = rerank_results("leave policy", self.candidates, model)[0]
        self.assertIn("rrf_score", best)
        self.assertIn("dense", best)
        self.assertIn("sparse", best)
        self.assertEqual(best["reranker_score"], 0.9)

    def test_returns_only_top_k(self):
        model = FakeReranker([0.2, 0.9, 0.6])
        results = rerank_results("leave policy", self.candidates, model, top_k=2)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["chunk"]["chunk_id"], "c2")

    def test_empty_candidates(self):
        model = FakeReranker([])
        self.assertEqual(rerank_results("leave policy", [], model), [])
        self.assertIsNone(model.received_pairs)

    def test_rejects_score_count_mismatch(self):
        with self.assertRaises(ValueError):
            rerank_results("leave policy", self.candidates, FakeReranker([0.4]))

    def test_rejects_empty_query(self):
        with self.assertRaises(ValueError):
            rerank_results(" ", self.candidates, FakeReranker([0.2, 0.9, 0.6]))

    def test_rejects_non_finite_scores(self):
        with self.assertRaises(ValueError):
            rerank_results("leave policy", self.candidates, FakeReranker([0.2, float("nan"), 0.6]))


if __name__ == "__main__":
    unittest.main()
