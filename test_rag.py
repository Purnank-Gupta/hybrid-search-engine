"""Unit tests for the Baseline RAG module (run: python -m unittest -v)."""

import json
import unittest
from types import SimpleNamespace

from rag import assemble_context, build_rag_messages, generate_rag_answer


class FakeGroqClient:
    def __init__(self, content):
        self.content = content
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self.create)
        )
        self.last_request = None

    def create(self, **kwargs):
        self.last_request = kwargs
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=self.content)
                )
            ],
            usage={"prompt_tokens": 100, "completion_tokens": 30},
        )


class BaselineRAGTests(unittest.TestCase):
    def setUp(self):
        self.retrieval = {
            "query": "What is the annual leave policy?",
            "hybrid_results": [
                {
                    "rrf_score": 0.03,
                    "chunk": {
                        "chunk_id": "doc1_0",
                        "document_id": "doc1",
                        "filename": "northstar.docx",
                        "page": None,
                        "text": "Employees receive 20 days of paid annual leave each calendar year.",
                    },
                },
                {
                    "rrf_score": 0.02,
                    "chunk": {
                        "chunk_id": "doc2_0",
                        "document_id": "doc2",
                        "filename": "northstar.txt",
                        "page": None,
                        "text": "  EMPLOYEES receive 20 days of paid annual leave each calendar year.  ",
                    },
                },
            ],
        }

    def test_duplicate_chunks_are_deduplicated(self):
        result = assemble_context(self.retrieval)
        self.assertEqual(len(result["sources"]), 1)
        self.assertEqual(result["sources"][0]["source_id"], "S1")
        self.assertEqual(len(result["sources"][0]["duplicate_sources"]), 1)
        self.assertIn("[S1]", result["context"])

    def test_empty_retrieval_abstains_without_calling_model(self):
        result = generate_rag_answer(
            "What is parental leave?", {"hybrid_results": []}, "unused-key"
        )
        self.assertEqual(result["status"], "insufficient_context")
        self.assertFalse(result["answerable"])
        self.assertEqual(result["sources"], [])

    def test_prompt_contains_abstention_rule_and_context(self):
        assembled = assemble_context(self.retrieval)
        messages = build_rag_messages("What is annual leave?", assembled["context"])
        self.assertIn("annual leave is not evidence about parental leave", messages[0]["content"])
        self.assertIn("northstar.docx", messages[1]["content"])

    def test_answer_accepts_only_known_source_ids(self):
        fake = FakeGroqClient(json.dumps({
            "answerable": True,
            "answer": "Employees receive 20 days of paid annual leave [S1].",
            "source_ids": ["S1", "S99"],
        }))
        result = generate_rag_answer(
            "What is the annual leave policy?", self.retrieval, "test-key", client=fake
        )
        self.assertEqual(result["status"], "success")
        self.assertEqual([s["source_id"] for s in result["sources"]], ["S1"])
        self.assertEqual(fake.last_request["model"], "qwen/qwen3.8-27b")
        self.assertEqual(fake.last_request["response_format"], {"type": "json_object"})
        self.assertEqual(fake.last_request["max_completion_tokens"], 1_000)
        self.assertEqual(fake.last_request["reasoning_effort"], "none")
        self.assertEqual(fake.last_request["reasoning_format"], "hidden")

    def test_unsupported_inline_source_causes_abstention(self):
        fake = FakeGroqClient(json.dumps({
            "answerable": True,
            "answer": "The policy allows 20 days [S99].",
            "source_ids": ["S1"],
        }))
        result = generate_rag_answer(
            "What is the annual leave policy?", self.retrieval, "test-key", client=fake
        )
        self.assertEqual(result["status"], "insufficient_context")
        self.assertFalse(result["answerable"])

    def test_model_can_abstain_when_related_context_is_irrelevant(self):
        fake = FakeGroqClient(json.dumps({
            "answerable": False,
            "answer": "The available documents do not describe parental leave.",
            "source_ids": [],
        }))
        result = generate_rag_answer(
            "What is the parental leave policy?", self.retrieval, "test-key", client=fake
        )
        self.assertEqual(result["status"], "insufficient_context")
        self.assertEqual(result["sources"], [])

    def test_bad_context_limit_is_rejected(self):
        with self.assertRaises(ValueError):
            assemble_context(self.retrieval, max_context_chars=0)


if __name__ == "__main__":
    unittest.main()
