"""Cross-Encoder reranking utilities for hybrid retrieval."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from sentence_transformers import CrossEncoder

RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def load_reranker() -> CrossEncoder:
    """Load the pretrained Cross-Encoder (cached by the Streamlit app)."""
    return CrossEncoder(RERANKER_MODEL_NAME)


def rerank_results(
    query: str,
    candidates: List[Dict[str, Any]],
    reranker: Any,
    top_k: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Score fused candidates and preserve their original retrieval metadata.

    Scores are relevance-ranking signals, not calibrated probabilities.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if top_k is not None and (not isinstance(top_k, int) or top_k < 1):
        raise ValueError("top_k must be a positive integer or None")
    if not candidates:
        return []

    pairs = []
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, dict):
            raise ValueError(f"Candidate at index {index} must be a dictionary")
        chunk = candidate.get("chunk")
        text = chunk.get("text") if isinstance(chunk, dict) else None
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Candidate at index {index} has no valid chunk text")
        pairs.append([query.strip(), text])

    scores = reranker.predict(pairs, batch_size=16, show_progress_bar=False)
    if hasattr(scores, "tolist"):
        scores = scores.tolist()
    elif isinstance(scores, (int, float)):
        scores = [scores]
    else:
        scores = list(scores)

    if len(scores) != len(candidates):
        raise ValueError(
            f"Cross-Encoder returned {len(scores)} scores for {len(candidates)} candidates"
        )

    ranked = []
    for candidate, score in zip(candidates, scores):
        score = float(score)
        if not math.isfinite(score):
            raise ValueError("Cross-Encoder returned a non-finite score")
        item = dict(candidate)
        item["reranker_score"] = score
        ranked.append(item)

    ranked.sort(key=lambda item: item["reranker_score"], reverse=True)
    for rank, item in enumerate(ranked, start=1):
        item["reranker_rank"] = rank

    return ranked[:top_k] if top_k is not None else ranked
