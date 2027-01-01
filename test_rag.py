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
        fake = FjG‘Ü›ÜPÛY[
œÛÛ‹™[\ÊÂˆ˜[œİÙ\˜X›HˆYKˆ˜[œİÙ\ˆˆ‘[\ŞYY\È™XÙZ]™HŒ^\ÈÙˆZY[›X[X]™HÔÌWKˆ‹ˆœÛİ\˜ÙWÚYÈˆÈ”ÌH‹”ÎNH—KˆJJBˆ™\İ[HÙ[™\˜]WÜ˜Y×Ø[œİÙ\Šˆ•Ú]\ÈH[›X[X]™HÛXŞOÈ‹Ù[‹œ™]šY]˜[\İZÙ^H‹ÛY[Y˜ZÙBˆ
BˆÙ[‹˜\ÜÙ\\]X[
™\İ[Èœİ]\È—KœİXØÙ\ÜÈŠBˆÙ[‹˜\ÜÙ\\]X[
ÜÖÈœÛİ\˜ÙWÚY—H›ÜˆÈ[ˆ™\İ[ÈœÛİ\˜Ù\È—WKÈ”ÌH—JBˆÙ[‹˜\ÜÙ\\]X[
˜ZÙK›\İÜ™\]Y\İÈ›[Ù[—Kœ]Ù[‹Ü]Ù[ŒËLØˆŠBˆÙ[‹˜\ÜÙ\\]X[
˜ZÙK›\İÜ™\]Y\İÈœ™\ÜÛœÙWÙ›Ü›X]—KÈ\HˆšœÛÛ—ÛØš™XİŸJBˆÙ[‹˜\ÜÙ\\]X[
˜ZÙK›\İÜ™\]Y\İÈ›X^ØÛÛ\][Û—İÚÙ[œÈ—KWÌ
BˆÙ[‹˜\ÜÙ\\]X[
˜ZÙK›\İÜ™\]Y\İÈœ™X\ÛÛš[™×ÙY™›Ü—K››Û™HŠBˆÙ[‹˜\ÜÙ\\]X[
˜ZÙK›\İÜ™\]Y\İÈœ™X\ÛÛš[™×Ù›Ü›X]—KšY[ˆŠB‚ˆYˆ\İİ[œİ\ÜYÚ[›[™WÜÛİ\˜ÙWØØ]\Ù\×ØXœİ[[ÛŠÙ[ŠN‚ˆ˜ZÙHH˜ZÙQÜ›ÜPÛY[
œÛÛ‹™[\ÊÂˆ˜[œİÙ\˜X›HˆYKˆ˜[œİÙ\ˆˆ•HÛXŞH[İÜÈŒ^\ÈÔÎNWKˆ‹ˆœÛİ\˜ÙWÚYÈˆÈ”ÌH—KˆJJBˆ™\İ[HÙ[™\˜]WÜ˜Y×Ø[œİÙ\Šˆ•Ú]\ÈH[›X[X]™HÛXŞOÈ‹Ù[‹œ™]šY]˜[\İZÙ^H‹ÛY[Y˜ZÙBˆ
BˆÙ[‹˜\ÜÙ\\]X[
™\İ[Èœİ]\È—Kš[œİY™šXÚY[ØÛÛ^ŠBˆÙ[‹˜\ÜÙ\˜[ÙJ™\İ[È˜[œİÙ\˜X›H—JB‚ˆYˆ\İÛ[Ù[ØØ[—ØXœİZ[—İÚ[—Ü™[]YØÛÛ^Ú\×Ú\œ™[]˜[
Ù[ŠN‚ˆ˜ZÙHHš‘äw&÷6Æ–VçB†§6öâæGV×2‡°¢&ç7vW&&ÆR#¢fÇ6RÀ¢&ç7vW"#¢%F†Rf–Æ&ÆRFö7VÖVçG2Fòæ÷BFW67&–&R&VçFÂÆVfRâ"À¢'6÷W&6Uö–G2#¢µÒÀ¢Ò’¢&W7VÇBÒvVæW&FU÷&uöç7vW"€¢%v†B—2F†R&VçFÂÆVfRöÆ–7“ò"Â6VÆbç&WG&–WfÂÂ'FW7BÖ¶W’"Â6Æ–VçCÖf¶P¢¢6VÆbæ76W'DWVÂ‡&W7VÇE²'7FGW2%ÒÂ&–ç7Vff–6–VçEö6öçFW‡B"¢6VÆbæ76W'DWVÂ‡&W7VÇE²'6÷W&6W2%ÒÂµÒ ¢FVbFW7Eö&Eö6öçFW‡EöÆ–Ö—Eö—5÷&V¦V7FVB‡6VÆb“ ¢v—F‚6VÆbæ76W'E&—6W2…fÇVTW'&÷"“ ¢76VÖ&ÆUö6öçFW‡B‡6VÆbç&WG&–WfÂÂÖ…ö6öçFW‡Eö6†'3Ó  ¦–bõöæÖUõòÓÒ%õöÖ–åõò# ¢Væ—GFW7BæÖ–â‚ 