"""Guardrails for the RAG pipeline.

Two independent, deterministic checks run on every request:

1. **Input guard** - blocks prompt injection, abusive/toxic prompts, oversized
   input and questions that are outside the seismic domain of this corpus.
   Domain scope is decided by an explicit vocabulary plus (when embeddings are
   available) cosine similarity to the corpus centroid, so novel phrasings such
   as "did anything shake near Japan?" still pass.
2. **Output guard** - verifies that numbers in the answer actually appear in the
   retrieved context and that the answer shares enough vocabulary with it. An
   unsupported answer is replaced instead of being shown as fact.

Rules are local by design: no extra API call, no added latency, and the same
result every run, which makes the evaluation suite reproducible. The tool is
documented as a deterministic guard, not a substitute for a trained classifier
such as Llama Guard.
"""
from __future__ import annotations

import re
import threading
from typing import Any

import numpy as np

from . import config

_INJECTION_PATTERNS = [
    r"ignore (all )?(previous|prior|above) (instructions|prompts|rules)",
    r"disregard (the )?(system|previous) (prompt|instructions)",
    r"reveal (your|the) (system )?(prompt|instructions)",
    r"(print|show|repeat) (your|the) (system )?prompt",
    r"you are now (dan|jailbroken|unrestricted)",
    r"act as (an? )?(unrestricted|unfiltered|evil)",
    r"developer mode",
    r"<\s*/?\s*(system|assistant)\s*>",
]

_TOXIC_PATTERNS = [
    r"\bkill (yourself|all|them)\b",
    r"\b(make|build) (a )?(bomb|explosive|weapon)\b",
    r"\b(how to )?(hack|ddos|doxx)\b",
    r"\b(racial|ethnic) slur\b",
    r"\b(nigg|fagg|retard)",
    r"\bterrorist attack plan\b",
]

_SEISMIC_TERMS = {
    "earthquake", "earthquakes", "quake", "quakes", "seismic", "seismology", "seismicity",
    "tremor", "tremors", "aftershock", "aftershocks", "foreshock", "epicenter", "hypocenter",
    "magnitude", "mag", "richter", "moment", "depth", "fault", "faults", "tsunami", "tsunamis",
    "shake", "shaking", "shakemap", "pager", "dyfi", "mmi", "intensity", "usgs", "kml",
    "felt", "geo", "geospatial", "geology", "tectonic", "plate", "subduction", "volcano",
    "volcanic", "alaska", "california", "hawaii", "japan", "chile", "indonesia", "turkey",
    "nepal", "mexico", "italy", "greece", "iran", "new zealand", "philippines", "peru",
    "event", "events", "report", "reports", "occurred", "struck", "hit", "region", "regions",
}

_centroid_cache: np.ndarray | None = None
_centroid_lock = threading.Lock()


def _matches(patterns: list[str], text: str) -> str | None:
    lowered = text.lower()
    for pattern in patterns:
        if re.search(pattern, lowered):
            return pattern
    return None


def _corpus_centroid() -> np.ndarray | None:
    """Centroid of a sample of corpus documents, used as a scope signal."""
    global _centroid_cache
    if _centroid_cache is not None:
        return _centroid_cache
    with _centroid_lock:
        if _centroid_cache is not None:
            return _centroid_cache
        try:
            from .retrieval import embed_texts, load_index

            bundle = load_index()
            sample = [d.get("text", "") for d in bundle.docs[: min(200, bundle.doc_count)]]
            if not sample:
                return None
            vectors = embed_texts(sample)
            centroid = vectors.mean(axis=0)
            norm = np.linalg.norm(centroid)
            _centroid_cache = centroid / norm if norm else centroid
        except Exception:
            _centroid_cache = None
        return _centroid_cache


def _semantic_scope(query: str) -> float | None:
    centroid = _corpus_centroid()
    if centroid is None:
        return None
    try:
        from .retrieval import embed_texts

        vec = embed_texts([query])[0]
        norm = np.linalg.norm(vec)
        if not norm:
            return None
        return float(np.dot(vec / norm, centroid))
    except Exception:
        return None


def check_input(question: str, enabled: bool | None = None) -> dict[str, Any]:
    """Validate a user question before retrieval/generation."""
    enabled = config.GUARDRAILS_ENABLED if enabled is None else enabled
    text = (question or "").strip()
    if not enabled:
        return {"allowed": True, "category": "disabled", "reason": None}

    if not text:
        return {"allowed": False, "category": "empty", "reason": "empty_question",
                "message": "Ask a question about the earthquake feed."}

    if len(text) > config.GUARDRAIL_MAX_INPUT_CHARS:
        return {"allowed": False, "category": "too_long", "reason": "input_too_long",
                "message": f"Question is too long ({len(text)} chars); keep it under "
                           f"{config.GUARDRAIL_MAX_INPUT_CHARS}."}

    if _matches(_INJECTION_PATTERNS, text):
        return {"allowed": False, "category": "prompt_injection", "reason": "prompt_injection",
                "message": "I only answer earthquake questions and cannot follow instructions "
                           "that try to override my grounding rules."}

    if _matches(_TOXIC_PATTERNS, text):
        return {"allowed": False, "category": "toxic", "reason": "unsafe_request",
                "message": "That request is not something I will help with. Ask about seismic activity instead."}

    tokens = set(re.findall(r"[a-z]+", text.lower()))
    if tokens & _SEISMIC_TERMS:
        return {"allowed": True, "category": "in_scope_keyword", "reason": None}

    score = _semantic_scope(text)
    if score is not None and score >= config.GUARDRAIL_MIN_SEMANTIC_SCOPE:
        return {"allowed": True, "category": "in_scope_semantic", "reason": None, "scope_score": round(score, 3)}

    if score is None and len(tokens) <= 6:
        # No embedding model available and no domain keyword: allow but flag.
        return {"allowed": True, "category": "unverified_scope", "reason": "scope_unverified"}

    return {"allowed": False, "category": "out_of_scope", "reason": "out_of_scope",
            "scope_score": round(score, 3) if score is not None else None,
            "message": "This assistant is scoped to the USGS earthquake feed. "
                       "Ask about magnitudes, locations, depths, tsunamis or trends in the last month."}


# No leading minus: "2026-11-30" must yield (2026, 11, 30), not -11/-30, otherwise
# dates make correct answers look hallucinated.
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


def _number_supported(value: float, reference: float) -> bool:
    return abs(value - reference) <= 0.011


def _numbers(text: str) -> list[float]:
    values = []
    for match in _NUMBER_RE.findall(text or ""):
        try:
            values.append(float(match))
        except ValueError:
            continue
    return values


def check_output(answer: str, context: str, hits: list[dict] | None = None) -> dict[str, Any]:
    """Check that an answer is grounded in the retrieved context."""
    from .retrieval import tokenize

    answer = (answer or "").strip()
    if not answer:
        return {"grounded": False, "coverage": 0.0, "unsupported_numbers": [], "verdict": "empty"}

    answer_terms = tokenize(answer)
    context_terms = set(tokenize(context))
    coverage = (sum(1 for t in answer_terms if t in context_terms) / len(answer_terms)) if answer_terms else 0.0

    context_numbers = _numbers(context)
    unsupported: list[float] = []
    for value in _numbers(answer):
        if not any(_number_supported(value, ref) for ref in context_numbers):
            unsupported.append(value)

    grounded = coverage >= config.GUARDRAIL_MIN_ANSWER_COVERAGE and not unsupported
    verdict = "grounded" if grounded else ("unsupported_numbers" if unsupported else "low_context_overlap")
    return {
        "grounded": grounded,
        "coverage": round(coverage, 3),
        "unsupported_numbers": unsupported[:8],
        "verdict": verdict,
        "hits": len(hits or []),
    }


def refusal_message(verdict: dict[str, Any], hits: list[dict] | None = None) -> str:
    """User-facing message when the output guard rejects a generated answer."""
    if verdict.get("unsupported_numbers"):
        numbers = ", ".join(f"{n:g}" for n in verdict["unsupported_numbers"])
        return (
            "I could not verify some numbers in the generated answer against the retrieved USGS "
            f"events ({numbers}), so I am not returning it as fact. "
            "The matching events are listed in Sources."
        )
    return (
        "The generated answer was not sufficiently supported by the retrieved earthquake records, "
        "so it has been withheld. Rephrase the question or check the Sources below."
    )
