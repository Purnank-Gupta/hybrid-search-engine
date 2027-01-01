"""Baseline RAG orchestration for the Hybrid Search Engine.

The existing hybrid retriever remains responsible for retrieval. This module
assembles evidence, asks the Groq-hosted Qwen model to assess answerability and
generate a grounded response, and validates returned source identifiers.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Optional

DEFAULT_LLM_MODEL = "qwen/qwen3.8-27b"
DEFAULT_MAX_CONTEXT_CHARS = 16_000
DEFAULT_MAX_TOKENS = 1_000


class RAGError(Exception):
    """Raised when RAG input or model output cannot be processed safely."""


def _normalise_for_deduplication(text: str) -> str:
    """Normalise whitespace and case for exact-content duplicate detection."""
    return " ".join(text.casefold().split())


def _extract_chunk(item: Dict[str, Any]) -> Dict[str, Any]:
    """Support the repository's hybrid result shape: {"chunk": ..., ...}."""
    chunk = item.get("chunk", item)
    if not isinstance(chunk, dict):
        return {}
    return chunk


def assemble_context(
    retrieval_result: Any,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> Dict[str, Any]:
    """Build a source-labelled context from hybrid results.

    Exact duplicate chunk text is included only once. Other filenames/pages
    containing the same text are retained in ``duplicate_sources`` so evidence
    is not silently attributed to a document that was not retrieved.
    """
    if max_context_chars <= 0:
        raise ValueError("max_context_chars must be greater than zero")

    if isinstance(retrieval_result, dict):
        items = retrieval_result.get("hybrid_results", [])
    elif isinstance(retrieval_result, list):
        items = retrieval_result
    else:
        items = []

    sources: List[Dict[str, Any]] = []
    seen_text: Dict[str, Dict[str, Any]] = {}
    remaining = max_context_chars

    for item in items:
        if not isinstance(item, dict):
            continue
        chunk = _extract_chunk(item)
        text = str(chunk.get("text") or "").strip()
        if not text:
            continue

        filename = str(chunk.get("filename") or chunk.get("title") or "Unknown source")
        page = chunk.get("page")
        chunk_id = str(chunk.get("chunk_id") or "")
        document_id = str(chunk.get("document_id") or "")
        key = _normalise_for_deduplication(text)

        source_metadata = {
            "filename": filename,
            "page": page,
            "chunk_id": chunk_id,
            "document_id": document_id,
            "rrf_score": item.get("rrf_score"),
        }

        if key in seen_text:
            primary = seen_text[key]
            if source_metadata not in primary["duplicate_sources"] and (
                filename != primary["filename"]
                or page != primary["page"]
                or chunk_id != primary["chunk_id"]
            ):
                primary["duplicate_sources"].append(source_metadata)
            continue

        source_id = f"S{len(sources) + 1}"
        header = (
            f"[{source_id}]\n"
            f"Source: {filename}\n"
            f"Page: {page if page is not None else 'N/A'}\n"
            f"Chunk ID: {chunk_id or 'N/A'}\n"
            "Evidence:\n"
        )
        separator = "\n\n"
        available = remaining - len(header) - len(separator)
        if available <= 0:
            break

        included_text = text[:available]
        if len(included_text) < len(text):
            included_text = included_text.rsplit(" ", 1)[0] or included_text

        source = {
            "source_id": source_id,
            **source_metadata,
            "text": included_text,
            "duplicate_sources": [],
        }
        sources.append(source)
        seen_text[key] = source
        remaining -= len(header) + len(included_text) + len(separator)

        if remaining <= 0:
            break

    context_parts = []
    for source in sources:
        context_parts.append(
            f"[{source['source_id']}]\n"
            f"Source: {source['filename']}\n"
            f"Page: {source['page'] if source['page'] is not None else 'N/A'}\n"
            f"Chunk ID: {source['chunk_id'] or 'N/A'}\n"
            f"Evidence:\n{source['text']}"
        )

    return {
        "context": "\n\n".join(context_parts),
        "sources": sources,
        "source_ids": [source["source_id"] for source in sources],
    }


def build_rag_messages(question: str, context: str) -> List[Dict[str, str]]:
    """Create the system and user messages for grounded RAG generation."""
    if not question or not question.strip():
        raise ValueError("Question cannot be empty")
    if not context or not context.strip():
        raise ValueError("Context cannot be empty")

    system_prompt = """You are a careful assistant answering questions from retrieved documents.
Use only the evidence supplied in the user's context. Do not use outside knowledge
or make assumptions to fill gaps.

Before answering, determine whether the supplied evidence directly and sufficiently
answers the question. Similar wording or a related topic is not enough. For example,
annual leave is not evidence about parental leave.

Return only one valid JSON object with exactly these keys:
{
  "answerable": true or false,
  "answer": "A concise answer, or an abstention message",
  "source_ids": ["S1", "S2"]
}

Rules:
- If the evidence is missing, irrelevant, contradictory, or insufficient, set
  answerable to false, source_ids to [], and clearly say the available documents
  do not contain enough information to answer.
- If answerable is true, every factual claim must be supported by the context.
- Cite the evidence inline using only the supplied identifiers, e.g. [S1].
- source_ids must contain only identifiers that actually appear in the context.
- Do not invent sources, policies, numbers, dates, or conditions.
- Do not include Markdown fences or text outside the JSON object."""

    user_prompt = f"""Retrieved context:
{context}

Question:
{question.strip()}

Assess whether the context is sufficient, then answer using the required JSON format."""

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _make_groq_client(api_key: str) -> Any:
    """Import the SDK lazily so context helpers and unit tests need no SDK."""
    try:
        from groq import Groq
    except ImportError as exc:  # pragma: no cover - depends on deployment env
        raise RAGError(
            "The Groq SDK is missing. Add 'groq' to requirements.txt and redeploy."
        ) from exc
    return Groq(api_key=api_key)


def _abstention_result(
    assembled: Dict[str, Any],
    message: str = "The available documents do not contain enough information to answer this question.",
    status: str = "insufficient_context",
) -> Dict[str, Any]:
    return {
        "status": status,
        "answer": message,
        "answerable": False,
        "sources": [],
        "context_sources": assembled.get("sources", []),
        "model": DEFAULT_LLM_MODEL,
        "usage": None,
    }


def generate_rag_answer(
    question: str,
    retrieval_result: Any,
    api_key: str,
    model: str = DEFAULT_LLM_MODEL,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    client: Optional[Any] = None,
) -> Dict[str, Any]:
    """Validate evidence and generate one grounded answer using Groq.

    Sufficiency assessment and answer generation share one structured model
    request to conserve free-tier requests. The returned source IDs are
    checked against the sources actually supplied to the model.
"""
    assembled = assemble_context(retrieval_result, max_context_chars=max_context_chars)
    if not assembled["sources"]:
        return _abstention_result(assembled)

    if not api_key or not api_key.strip():
        return {
            **_abstention_result(assembled, "Groq API key is not configured.", "configuration_error"),
            "context_sources": assembled["sources"],
        }

    allowed_ids = set(assembled["source_ids"])
    messages = build_rag_messages(question, assembled["context"])

    try:
        groq_client = client or _make_groq_client(api_key)
        response = groq_client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.1,
            max_completion_tokens=max_tokens,
            reasoning_effort="none",
            reasoning_format="hidden",
            response_format={"type": "json_object"},
        )
        message_content = response.choices[0].message.content or ""
        payload = json.loads(message_content)
    except Exception as exc:
        # Keep raw provider errors out of the user-facing answer; they can
        # contain request details and are better handled in server logs.
        return {
            "status": "generation_error",
            "answer": "The language model could not generate an answer. Please try again.",
            "answerable": False,
            "sources": [],
            "context_sources": assembled["sources"],
            "model": model,
            "usage": None,
            "error_type": type(exc).__name__,
        }

    if not isinstance(payload, dict):
        return _abstention_result(
            assembled,
            "The language model returned an invalid response. Please try again.",
            "invalid_model_response",
        )

    answerable = payload.get("answerable") is True
    answer = str(payload.get("answer") or "").strip()
    proposed_ids = payload.get("source_ids", [])
    if not isinstance(proposed_ids, list):
        proposed_ids = []

    # Accept only source IDs created by this request.
    valid_ids = []
    for source_id in proposed_ids:
        if isinstance(source_id, str) and source_id in allowed_ids and source_id not in valid_ids:
            valid_ids.append(source_id)

    inline_ids = re.findall(r"\[(S\d+)\]", answer)
    invalid_inline_ids = [source_id for source_id in inline_ids if source_id not in allowed_ids]
    for source_id in inline_ids:
        if source_id in allowed_ids and source_id not in valid_ids:
            valid_ids.append(source_id)

    if not answerable:
        return {
            "status": "insufficient_context",
            "answer": answer or "The available documents do not contain enough information to answer this question.",
            "answerable": False,
            "sources": [],
            "context_sources": assembled["sources"],
            "model": model,
            "usage": getattr(response, "usage", None),
        }

    # A positive answer without at least one valid evidence reference is not
    # accepted. This is a conservative guard, not a guarantee against all
    # hallucinations or incorrect model judgements.
    if not answer or not valid_ids or invalid_inline_ids:
        return {
            "status": "insufficient_context",
            "answer": "The available evidence could not be reliably tied to a source, so I cannot provide a grounded answer.",
            "answerable": False,
            "sources": [],
            "context_sources": assembled["sources"],
            "model": model,
            "usage": getattr(response, "usage", None),
        }

    source_lookup = {source["source_id"]: source for source in assembled["sources"]}
    selected_sources = [source_lookup[source_id] for source_id in valid_ids]

    # Make sure citations are visible even if the model lists sources but omits
    # an inline citation in its answer text.
    if not inline_ids:
        answer = answer.rstrip() + "\n\nSources: " + ", ".join(f"[{sid}]" for sid in valid_ids)

    return {
        "status": "success",
        "answer": answer,
        "answerable": True,
        "sources": selected_sources,
        "context_sources": assembled["sources"],
        "model": model,
        "usage": getattr(response, "usage", None),
    }
