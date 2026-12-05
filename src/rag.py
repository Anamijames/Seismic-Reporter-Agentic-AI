"""RAG orchestration: hybrid retrieval -> guardrails -> grounded generation.

Public API used by the Streamlit app and the evaluation harness:
``query_rag``, ``refresh_index``, ``ensure_index_fresh``, ``index_age_minutes``,
``start_index_refresh_scheduler`` and ``generate_with_groq``.
"""
from __future__ import annotations

import json
import logging
import os
import time
import threading
from datetime import datetime, timezone
from typing import Any

import requests
from dotenv import load_dotenv

from . import analytics, config, guardrails
from .index_lock import serialize_index_access
from .retrieval import (  # noqa: F401  (re-exported)
    append_to_index,
    build_index,
    hybrid_search,
    index_matches_document_count,
    load_index,
)

load_dotenv()

_index_scheduler_started = False
_index_scheduler_lock = threading.Lock()
_query_log_lock = threading.Lock()
_logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are Seismic Reporter, a careful analyst answering questions about USGS earthquake "
    "records from the past month.\n"
    "Rules:\n"
    "1. Use ONLY the retrieved evidence and dataset statistics in the context. Never invent events, "
    "magnitudes, dates, places or counts.\n"
    "2. Cite event ids in parentheses, for example (us6000uee5).\n"
    "3. If the context does not contain the answer, say what is missing instead of guessing.\n"
    "4. State magnitudes as M<value>, times in UTC, depths in km. Prefer numbers copied exactly.\n"
    "5. Answer in at most 4 sentences and do NOT enumerate events unless the user asks for a list; "
    "for counting or ranking questions quote the dataset statistic exactly."
)


# --- Index lifecycle ---------------------------------------------------------
def _manifest() -> dict[str, Any]:
    if os.path.exists(config.MANIFEST_PATH):
        try:
            with open(config.MANIFEST_PATH, "r", encoding="utf-8") as handle:
                return json.load(handle)
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def _latest_mtime() -> float:
    paths = [
        config.FAISS_INDEX_PATH,
        config.BM25_INDEX_PATH,
        config.DOCS_PATH,
        config.MANIFEST_PATH,
    ]
    mtimes = [os.path.getmtime(path) for path in paths if os.path.exists(path)]
    return max(mtimes) if mtimes else 0.0


def _index_files_exist() -> bool:
    return os.path.exists(config.FAISS_INDEX_PATH) and os.path.exists(config.BM25_INDEX_PATH)


def index_age_minutes() -> float | None:
    latest = _latest_mtime()
    if latest <= 0:
        return None
    return (time.time() - latest) / 60.0


def index_status() -> dict[str, Any]:
    manifest = _manifest()
    age = index_age_minutes()
    return {
        "ready": _index_files_exist(),
        "doc_count": manifest.get("doc_count"),
        "built_at": datetime.fromtimestamp(manifest["built_at"], tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        if manifest.get("built_at")
        else None,
        "age_minutes": round(age, 1) if age is not None else None,
        "feed_updated": (manifest.get("provenance") or {}).get("feed_updated"),
        "source": (manifest.get("provenance") or {}).get("source"),
        "embed_model": manifest.get("embed_model"),
        "refresh_minutes": config.INDEX_REFRESH_MINUTES,
    }


@serialize_index_access
def refresh_index(force_full: bool = False) -> dict[str, Any]:
    """Sync the index with the newest KML feed.

    Only newly published events are re-embedded (incremental update). A full
    rebuild happens when the index is missing, when events have rolled out of
    the 30-day window, or when more than ``INCREMENTAL_MAX_CHURN`` of the corpus
    changed at once.
    """
    from .kml_feed import build_documents, load_docs_jsonl
    docs, provenance = build_documents()
    feed_ids = {d["id"] for d in docs}
    existing_docs = load_docs_jsonl()
    existing_ids = {d["id"] for d in existing_docs}
    new_docs = [d for d in docs if d["id"] not in existing_ids]
    removed = len(existing_ids - feed_ids)
    index_ready = _index_files_exist()
    index_consistent = index_ready and index_matches_document_count(len(existing_docs))
    churn = len(new_docs) / max(len(existing_docs), 1)
    churn_exceeded = churn > config.INCREMENTAL_MAX_CHURN and len(new_docs) > config.INCREMENTAL_MIN_NEW
    # The USGS window rolls continuously, so a few events always age out. Only a
    # large share stale enough to distort "last month" aggregates is worth a
    # 10-minute full re-embed; the rest is handled incrementally.
    removed_share = removed / max(len(existing_docs), 1)
    full_due = removed_share > config.FULL_REBUILD_REMOVED_SHARE

    if force_full or not index_consistent or full_due or churn_exceeded:
        build_index(docs, provenance=provenance)
        mode = "full"
    elif new_docs:
        append_to_index(new_docs, provenance=provenance)
        mode = "incremental"
    else:
        manifest = _manifest()
        manifest.setdefault("provenance", {})
        if manifest.get("provenance", {}).get("feed_updated") != provenance.get("feed_updated"):
            manifest["provenance"].update(provenance)
            with open(config.MANIFEST_PATH, "w", encoding="utf-8") as handle:
                json.dump(manifest, handle, indent=2)
        mode = "none"

    magnitudes = [
        d["meta"]["mag"] for d in docs if isinstance((d.get("meta") or {}).get("mag"), (int, float))
    ]
    return {
        "refreshed": mode != "none",
        "mode": mode,
        "doc_count": len(docs),
        "added": len(new_docs),
        "removed": removed,
        "removed_share": round(removed_share, 4),
        "source": provenance.get("source"),
        "feed_updated": provenance.get("feed_updated"),
        "max_magnitude": max(magnitudes) if magnitudes else None,
    }


def ensure_index_fresh(
    max_age_minutes: int | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Refresh only when the feed advanced or the index is older than the TTL."""
    from .kml_feed import feed_stamp

    max_age = config.INDEX_REFRESH_MINUTES if max_age_minutes is None else max_age_minutes
    age = index_age_minutes()
    manifest = _manifest()

    if not force and age is not None and age < max_age:
        known_stamp = (manifest.get("provenance") or {}).get("feed_updated")
        current_stamp = feed_stamp()
        if current_stamp and known_stamp and current_stamp == known_stamp:
            return {"refreshed": False, "reason": "feed unchanged", "age_minutes": round(age, 1)}
        if current_stamp and not known_stamp:
            pass

    result = refresh_index(force_full=False)
    result.update(
        {
            "reason": "forced" if force else ("missing" if age is None else f"stale/updated ({age:.1f}m)"),
            "age_minutes": round(age, 1) if age is not None else None,
        }
    )
    return result


def start_index_refresh_scheduler(interval_minutes: int | None = None) -> bool:
    """Background thread that keeps the index aligned with the live KML feed."""
    global _index_scheduler_started
    with _index_scheduler_lock:
        if _index_scheduler_started:
            return False
        _index_scheduler_started = True

    interval = max(60, int((interval_minutes or config.INDEX_REFRESH_MINUTES) * 60))

    def _loop() -> None:
        while True:
            try:
                ensure_index_fresh()
            except Exception:
                _logger.exception("Background earthquake index refresh failed")
            time.sleep(interval)

    threading.Thread(target=_loop, name="kml-index-refresh", daemon=True).start()
    return True


# --- Generation --------------------------------------------------------------
def _api_key() -> str:
    return (os.getenv("GROQ_API_KEY") or "").strip().strip('"').strip("'")


def generate_with_groq(model: str | None = None, prompt: str = "", max_tokens: int | None = None) -> str:
    """Call Groq Chat Completions, falling back across models the key can access."""
    api_key = _api_key()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing or empty (set in .env or Streamlit secrets)")

    endpoint = config.GROQ_API_BASE + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    candidates = [model or config.GROQ_MODEL] + [
        name for name in config.GROQ_FALLBACK_MODELS if name != (model or config.GROQ_MODEL)
    ]
    last_error = ""

    for candidate in candidates:
        payload = {
            "model": candidate,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": config.GROQ_TEMPERATURE,
            "max_tokens": max_tokens or config.RAG_MAX_TOKENS,
        }
        try:
            resp = requests.post(endpoint, headers=headers, json=payload, timeout=config.GROQ_TIMEOUT)
        except requests.RequestException as exc:
            raise RuntimeError(f"Groq request failed: {exc}") from exc

        # Free tiers rate-limit bursts; wait and retry the same model instead of
        # burning the fallback chain.
        for attempt in range(2):
            if resp.status_code != 429:
                break
            time.sleep(2 * (attempt + 1))
            try:
                resp = requests.post(endpoint, headers=headers, json=payload, timeout=config.GROQ_TIMEOUT)
            except requests.RequestException as exc:
                raise RuntimeError(f"Groq request failed: {exc}") from exc

        if resp.status_code == 401:
            raise RuntimeError("GROQ_API_KEY is invalid or revoked. Update it and redeploy.")
        if resp.status_code == 403:
            raise RuntimeError("Groq rejected the request with 403. Check key permissions and model name.")
        if resp.status_code == 429:
            last_error = f"{candidate}: rate limited"
            continue
        if resp.status_code in (400, 404) and ("model" in resp.text.lower()):
            last_error = f"{candidate}: {resp.text[:200]}"
            continue  # model unavailable to this key; try the next one
        if resp.status_code >= 400:
            raise RuntimeError(f"Groq API error {resp.status_code}: {resp.text[:500]}")

        choices = resp.json().get("choices", [])
        if not choices:
            last_error = f"{candidate}: no choices returned"
            continue
        content = (choices[0].get("message", {}).get("content") or "").strip()
        if content:
            return content
        last_error = f"{candidate}: empty content"

    raise RuntimeError(f"No usable Groq model. Tried: {', '.join(candidates)}. Last error: {last_error}")


def build_prompt(question: str, hits: list[dict[str, Any]], stats_block: str | None) -> str:
    evidence = []
    for position, hit in enumerate(hits, start=1):
        evidence.append(f"[EVENT {position}] id={hit['id']}\n{hit['text']}")
    context = "\n---\n".join(evidence) if evidence else "No matching events were retrieved."
    stats = (
        "AUTHORITATIVE DATASET STATISTICS (computed over the whole feed; quote these numbers exactly):\n"
        f"{stats_block}\n\n"
        if stats_block
        else ""
    )
    return (
        f"{stats}Context (retrieved USGS earthquake records):\n{context}\n\n"
        f"Question: {question}\n"
        "Answer using only the context above. Cite event ids. If the context is insufficient, say so.\nAnswer:"
    )


def _log_query(record: dict[str, Any]) -> None:
    if not config.QUERY_LOG_ENABLED:
        return
    try:
        os.makedirs(os.path.dirname(config.QUERY_LOG_PATH), exist_ok=True)
        with _query_log_lock:
            with open(config.QUERY_LOG_PATH, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _mlflow():
    if not config.MLFLOW_ENABLED:
        return None
    try:
        import mlflow

        if config.MLFLOW_TRACKING_URI:
            mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
        return mlflow
    except Exception:
        return None


def query_rag(
    question: str,
    k: int | None = None,
    ollama_model: str | None = None,  # kept for backward compatibility
    max_tokens: int | None = None,
    use_rerank: bool | None = None,
    use_guardrails: bool | None = None,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Answer a question with hybrid retrieval, guardrails and Groq generation."""
    started = time.time()
    k = k or config.RETRIEVAL_K
    use_guardrails = config.GUARDRAILS_ENABLED if use_guardrails is None else use_guardrails
    diagnostics: dict[str, Any] = {}
    hits: list[dict[str, Any]] = []
    stats_block: str | None = None
    context = ""

    guard = guardrails.check_input(question, enabled=use_guardrails)
    diagnostics["input_guardrail"] = guard
    if not guard.get("allowed"):
        _log_query(
            {
                "ts": datetime.now(timezone.utc).isoformat(),
                "question": question,
                "blocked": guard.get("reason"),
                "latency_ms": round((time.time() - started) * 1000, 1),
            }
        )
        return {
            "answer": guard.get("message", "I cannot help with that request."),
            "sources": [],
            "diagnostics": diagnostics,
            "blocked": True,
        }

    direct = None
    try:
        search = hybrid_search(question, k=k, rerank_enabled=use_rerank)
        hits = search["hits"]
        diagnostics["retrieval"] = search["diagnostics"]
        bundle = load_index()
        stats_block = analytics.build_context(bundle.docs, question)
        context = "\n---\n".join(hit["text"] for hit in hits)
        if stats_block:
            context = f"{context}\n\n{stats_block}"
        # Counting and ranking questions are computed, never generated.
        direct = analytics.answer_question(bundle.docs, question)
        prompt = build_prompt(question, hits, stats_block)
    except (FileNotFoundError, RuntimeError) as exc:
        diagnostics["retrieval_error"] = str(exc)
        prompt = build_prompt(question, [], None)

    error_message: str | None = None
    if direct is not None:
        answer = direct["answer"]
        diagnostics["answer_path"] = f"analytics:{direct.get('kind')}"
    elif not use_llm:
        answer = ""
        diagnostics["answer_path"] = "retrieval_only"
    else:
        diagnostics["answer_path"] = "llm"
        try:
            answer = generate_with_groq(config.GROQ_MODEL, prompt, max_tokens=max_tokens)
        except (RuntimeError, ValueError, OSError) as exc:
            error_message = str(exc)
            answer = (
                "I found matching earthquake records, but the language model is unavailable right now. "
                "The retrieved events are listed in Sources."
                if hits
                else "I could not generate an answer right now. Check the Groq API key and connectivity."
            )

    output_guard = (
        guardrails.check_output(answer, context, hits)
        if use_guardrails and not error_message and answer
        else None
    )
    if output_guard is not None:
        diagnostics["output_guardrail"] = output_guard
        if not output_guard["grounded"]:
            answer = guardrails.refusal_message(output_guard, hits)

    latency_ms = round((time.time() - started) * 1000, 1)
    diagnostics["latency_ms"] = latency_ms
    diagnostics["stats_included"] = bool(stats_block)

    result: dict[str, Any] = {"answer": answer, "sources": hits, "diagnostics": diagnostics}
    if error_message:
        result["error"] = error_message

    _log_query(
        {
            "ts": datetime.now(timezone.utc).isoformat(),
            "question": question,
            "answer": answer[:1200],
            "source_ids": [hit["id"] for hit in hits],
            "retrieval": diagnostics.get("retrieval"),
            "output_guardrail": output_guard,
            "error": error_message,
            "latency_ms": latency_ms,
        }
    )

    mlflow = _mlflow()
    if mlflow is not None:
        try:
            mlflow.set_experiment("rag_queries")
            with mlflow.start_run(run_name="query"):
                mlflow.log_metric("query_seconds", latency_ms / 1000.0)
                mlflow.log_metric("k", len(hits))
                mlflow.log_metric("grounded", 1 if (output_guard or {}).get("grounded") else 0)
                mlflow.set_tag("model", config.GROQ_MODEL)
        except Exception:
            pass
    return result


if __name__ == "__main__":
    print("This module provides build_index(), refresh_index() and query_rag().")
