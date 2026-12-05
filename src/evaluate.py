"""Deterministic RAG evaluation suite (Ragas-style metrics, no API dependency).

Usage
-----
    python -m src.evaluate --build-qa --limit 60      # regenerate the ground truth
    python -m src.evaluate --limit 60 --generator groq
    python -m src.evaluate --generator extractive     # offline / CI smoke run

Metrics
-------
* **context_recall** - are the ground-truth events (and their facts) present in
  the retrieved context?
* **faithfulness** - can every claim in the answer be traced back to the
  retrieved context? Numbers must match exactly (tolerance 0.011).
* **answer_relevance** - how close is the answer to the question (embedding
  cosine similarity, token overlap as fallback)?

The local scorer is intentionally deterministic so regressions are real; an
optional Ragas/TruLens pass can be layered on using ``requirements-eval.txt``.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np

from . import config

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


# --- Metric primitives -------------------------------------------------------
def _content_terms(text: str) -> list[str]:
    from .retrieval import tokenize

    return tokenize(text)


def _numbers(text: str) -> list[float]:
    values = []
    for raw in _NUMBER_RE.findall(text or ""):
        try:
            values.append(float(raw))
        except ValueError:
            continue
    return values


def _number_supported(value: float, pool: list[float]) -> bool:
    return any(abs(value - ref) <= 0.011 for ref in pool)


def faithfulness(answer: str, context: str) -> float:
    """Fraction of answer sentences supported by the retrieved context."""
    sentences = [s.strip() for s in _SENTENCE_RE.split(answer or "") if s.strip()]
    if not sentences:
        return 0.0
    context_terms = set(_content_terms(context))
    context_numbers = _numbers(context)
    supported = 0
    for sentence in sentences:
        terms = _content_terms(sentence)
        if not terms:
            continue
        coverage = sum(1 for t in terms if t in context_terms) / len(terms)
        numbers_ok = all(_number_supported(v, context_numbers) for v in _numbers(sentence))
        if coverage >= 0.6 and numbers_ok:
            supported += 1
    return supported / len(sentences)


def answer_relevance(question: str, answer: str) -> float:
    """Cosine similarity between question and answer embeddings (fallback: overlap)."""
    if not answer.strip():
        return 0.0
    try:
        from .retrieval import embed_texts

        vectors = embed_texts([question, answer])
        a, b = vectors[0], vectors[1]
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom:
            return float(np.dot(a, b) / denom)
    except Exception:
        pass
    q_terms = set(_content_terms(question))
    a_terms = set(_content_terms(answer))
    if not q_terms:
        return 0.0
    return len(q_terms & a_terms) / len(q_terms)


def context_recall(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    evidence: list[str],
    context: str,
) -> float:
    """Mean of event-id recall and evidence-fact recall."""
    scores: list[float] = []
    if relevant_ids:
        scores.append(len(set(retrieved_ids) & set(relevant_ids)) / len(set(relevant_ids)))
    if evidence:
        lowered = (context or "").lower()
        present = sum(1 for fact in evidence if str(fact).lower() in lowered)
        scores.append(present / len(evidence))
    return float(statistics.fmean(scores)) if scores else 0.0


# --- QA pair generation ------------------------------------------------------
def _fmt_mag(value: Any) -> str:
    return f"{value:g}" if isinstance(value, (int, float)) else "unknown"


def build_qa_pairs(limit: int = 60, seed: int = 7) -> list[dict[str, Any]]:
    """Generate deterministic question/context pairs from the current corpus."""
    from .kml_feed import load_docs_jsonl
    from .retrieval import load_index

    try:
        docs = load_index().docs
    except Exception:
        docs = load_docs_jsonl()
    if not docs:
        raise RuntimeError("No documents available; build the index or run ingestion first")

    events = [d for d in docs if isinstance((d.get("meta") or {}).get("mag"), (int, float))]
    events.sort(key=lambda d: -float(d["meta"]["mag"]))
    if not events:
        raise RuntimeError("No events with a reported magnitude in the corpus")

    import random

    rng = random.Random(seed)
    top = events[:24]
    sample = rng.sample(events, min(60, len(events)))

    strong = events[0]
    m5 = sum(1 for e in events if e["meta"]["mag"] >= 5.0)
    region_counts: dict[str, int] = {}
    for event in events:
        region = event["meta"].get("region") or "unknown"
        region_counts[region] = region_counts.get(region, 0) + 1
    top_region = max(region_counts.items(), key=lambda kv: kv[1])
    region_events = [e for e in events if (e["meta"].get("region") or "") == top_region[0]]
    shallow = [e for e in events if isinstance(e["meta"].get("depth_km"), (int, float)) and e["meta"]["depth_km"] < 70]
    deepest = max(
        (e for e in events if isinstance(e["meta"].get("depth_km"), (int, float))),
        key=lambda e: e["meta"]["depth_km"],
    )

    pairs: list[dict[str, Any]] = []

    def add(kind: str, question: str, ground_truth: str, evidence: list[str], ids: list[str]) -> None:
        pairs.append(
            {
                "id": f"qa-{len(pairs) + 1:03d}",
                "type": kind,
                "question": question,
                "ground_truth": ground_truth,
                "evidence": [e for e in evidence if e],
                "relevant_ids": ids,
            }
        )

    # Aggregate questions first (they exercise the analytics context block).
    add(
        "aggregate_count",
        "How many earthquakes of magnitude 5.0 or higher were recorded in the past month?",
        f"{m5} events at M5.0 or higher",
        [f"M5.0+: {m5}"],
        [],
    )
    add(
        "aggregate_strongest",
        "Which earthquake was the strongest in the past month?",
        f"{strong['meta']['title']} (M{_fmt_mag(strong['meta']['mag'])})",
        [strong["id"], f"Magnitude: {_fmt_mag(strong['meta']['mag'])}"],
        [strong["id"]],
    )
    add(
        "aggregate_region",
        "Which region had the most earthquakes this month?",
        f"{top_region[0]} with {top_region[1]} events",
        [top_region[0], str(top_region[1])],
        [],  # aggregate question: no single relevant event
    )
    add(
        "aggregate_depth",
        "How deep was the deepest earthquake recorded this month?",
        f"{deepest['meta']['depth_km']:.1f} km ({deepest['meta']['title']})",
        [f"{deepest['meta']['depth_km']:.1f} km"],
        [deepest["id"]],
    )
    add(
        "aggregate_shallow",
        "How many earthquakes this month were shallower than 70 km?",
        f"{len(shallow)} events",
        [f"events shallower than 70 km: {len(shallow)}"],
        [],
    )

    for event in top:
        meta = event["meta"]
        mag = _fmt_mag(meta["mag"])
        place = meta.get("place") or meta.get("title")
        date = meta.get("time_utc") or "an unrecorded time"
        # Event ids keep the question unambiguous: many distinct events share
        # the same "295 km ESE of ..." place string.
        add(
            "magnitude_lookup",
            f"What was the magnitude of earthquake {event['id']} near {place}?",
            f"M{mag}",
            [f"Magnitude: {mag}", event["id"]],
            [event["id"]],
        )
        add(
            "time_lookup",
            f"When did earthquake {event['id']} (M{mag}, near {place}) occur?",
            f"{date}",
            [date, event["id"]],
            [event["id"]],
        )
        if meta.get("depth_km") is not None:
            add(
                "depth_lookup",
                f"How deep was earthquake {event['id']} near {place}?",
                f"{meta['depth_km']:.1f} km",
                [f"{meta['depth_km']:.1f} km", event["id"]],
                [event["id"]],
            )
        add(
            "tsunami_check",
            f"Did earthquake {event['id']} (M{mag}, near {place}) trigger a tsunami?",
            "Yes" if meta.get("tsunami") else "No, the tsunami flag was not set",
            ["Tsunami flag: " + ("yes" if meta.get("tsunami") else "no"), event["id"]],
            [event["id"]],
        )
        if meta.get("alert"):
            add(
                "pager_alert",
                f"What was the PAGER alert level for earthquake {event['id']} (M{mag}, near {place})?",
                str(meta["alert"]),
                [f"PAGER alert level: {meta['alert']}", event["id"]],
                [event["id"]],
            )

    for event in sample:
        if len(pairs) >= limit:
            break
        meta = event["meta"]
        add(
            "event_id_lookup",
            f"What do the USGS records say about earthquake {event['id']}?",
            f"{meta.get('title')}",
            [event["id"], _fmt_mag(meta.get("mag"))],
            [event["id"]],
        )

    return pairs[:limit]


def write_qa_pairs(pairs: list[dict[str, Any]], path: str | None = None) -> str:
    path = path or config.EVAL_QA_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for pair in pairs:
            handle.write(json.dumps(pair, ensure_ascii=False) + "\n")
    return path


def load_qa_pairs(path: str | None = None) -> list[dict[str, Any]]:
    path = path or config.EVAL_QA_PATH
    if not os.path.exists(path):
        return []
    pairs = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    return pairs


# --- Runner ------------------------------------------------------------------
def _extractive_answer(question: str, hits: list[dict[str, Any]], stats: str | None) -> str:
    """Offline baseline: return the most relevant lines from the top hit."""
    if not hits:
        return "No matching earthquake records were retrieved."
    top = hits[0]
    lines = [line for line in top["text"].splitlines() if line.strip()]
    chosen = [line for line in lines[:6]]
    answer = "; ".join(chosen)
    if stats:
        answer += " " + stats.splitlines()[0]
    return answer + "."


def run_eval(
    limit: int | None = None,
    generator: str = "extractive",
    k: int | None = None,
    use_rerank: bool | None = None,
    use_guardrails: bool | None = None,
    report_path: str | None = None,
    pause_seconds: float = 0.0,
    use_ragas: bool = False,
) -> dict[str, Any]:
    from .rag import query_rag

    pairs = load_qa_pairs() or build_qa_pairs(limit or 60)
    if limit:
        pairs = pairs[:limit]
    if not pairs:
        raise RuntimeError("No QA pairs available; run with --build-qa first")

    results: list[dict[str, Any]] = []
    started = time.time()
    for pair in pairs:
        response = query_rag(
            pair["question"],
            k=k,
            use_rerank=use_rerank,
            use_guardrails=use_guardrails,
            use_llm=generator != "extractive",
        )
        hits = response.get("sources") or []
        context = "\n---\n".join(hit["text"] for hit in hits)
        stats_block = None
        try:
            from .analytics import build_context
            from .retrieval import load_index

            stats_block = build_context(load_index().docs, pair["question"])
        except Exception:
            stats_block = None
        if stats_block:
            context += "\n" + stats_block

        if generator == "extractive":
            answer = response.get("answer") or _extractive_answer(pair["question"], hits, stats_block)
        else:
            answer = response.get("answer", "")
            if response.get("error"):
                answer = response["answer"]  # graceful fallback text

        metrics = {
            "context_recall": round(context_recall(
                [h["id"] for h in hits], pair.get("relevant_ids", []), pair.get("evidence", []), context
            ), 3),
            "faithfulness": round(faithfulness(answer, context), 3),
            "answer_relevance": round(answer_relevance(pair["question"], answer), 3),
        }
        results.append(
            {
                "id": pair["id"],
                "type": pair.get("type"),
                "question": pair["question"],
                "ground_truth": pair.get("ground_truth"),
                "answer": answer,
                "source_ids": [h["id"] for h in hits],
                "retrieved_contexts": [h["text"] for h in hits],
                "metrics": metrics,
                "answer_path": (response.get("diagnostics") or {}).get("answer_path"),
                "blocked": bool(response.get("blocked")),
                "error": response.get("error"),
                "latency_ms": (response.get("diagnostics") or {}).get("latency_ms"),
            }
        )
        if pause_seconds:
            time.sleep(pause_seconds)

    # Failures (rate limits, guard refusals) must not inflate the quality metrics:
    # those answers are canned text, so score only questions the pipeline answered.
    scored = [r for r in results if not r.get("error") and not r.get("blocked")]
    errored = [r for r in results if r.get("error")]
    blocked = [r for r in results if r.get("blocked")]

    def _mean(key: str, rows: list[dict[str, Any]] | None = None) -> float:
        values = [r["metrics"][key] for r in (rows if rows is not None else scored)]
        return round(statistics.fmean(values), 3) if values else 0.0

    by_type: dict[str, dict[str, float]] = {}
    for kind in sorted({r["type"] for r in results}):
        subset = [r for r in scored if r["type"] == kind]
        if not subset:
            continue
        by_type[kind] = {
            "n": len(subset),
            "faithfulness": round(statistics.fmean(r["metrics"]["faithfulness"] for r in subset), 3),
            "answer_relevance": round(statistics.fmean(r["metrics"]["answer_relevance"] for r in subset), 3),
            "context_recall": round(statistics.fmean(r["metrics"]["context_recall"] for r in subset), 3),
        }

    failures = [
        r
        for r in results
        if r["metrics"]["faithfulness"] < 0.5 or r["metrics"]["context_recall"] < 0.5 or r["blocked"] or r["error"]
    ]
    latencies = [r["latency_ms"] for r in results if r.get("latency_ms")]

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "generator": generator,
        "n_questions": len(results),
        "k": k or config.RETRIEVAL_K,
        "rerank": config.RERANK_ENABLED if use_rerank is None else use_rerank,
        "guardrails": config.GUARDRAILS_ENABLED if use_guardrails is None else use_guardrails,
        "answered": len(scored),
        "error_count": len(errored),
        "blocked_count": len(blocked),
        "metrics": {
            "faithfulness": _mean("faithfulness"),
            "answer_relevance": _mean("answer_relevance"),
            "context_recall": _mean("context_recall"),
        },
        "latency_ms": {
            "mean": round(statistics.fmean(latencies), 1) if latencies else None,
            "p95": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 1) if latencies else None,
        },
        "by_type": by_type,
        "failure_count": len(failures),
        "failures": [
            {
                "id": r["id"],
                "type": r["type"],
                "question": r["question"],
                "metrics": r["metrics"],
                "source_ids": r["source_ids"],
                "blocked": r["blocked"],
                "error": r["error"],
            }
            for r in failures
        ],
        "results": results,
        "duration_seconds": round(time.time() - started, 1),
    }
    if use_ragas:
        report["ragas"] = _ragas_scores(results)

    report_path = report_path or config.EVAL_REPORT_PATH
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    with open(os.path.join(os.path.dirname(report_path), "report.md"), "w", encoding="utf-8") as handle:
        handle.write(_markdown(report))
    return report


def _ragas_scores(results: list[dict[str, Any]]) -> dict[str, Any]:
    try:
        from langchain_openai import ChatOpenAI
        from ragas import EvaluationDataset, evaluate as ragas_evaluate
        from ragas.embeddings import HuggingFaceEmbeddings
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import Faithfulness, LLMContextRecall, ResponseRelevancy
    except ImportError as exc:
        raise RuntimeError("Install the optional evaluation dependencies with `pip install -r requirements-eval.txt`.") from exc

    api_key = (os.getenv("GROQ_API_KEY") or "").strip().strip('"').strip("'")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is required for the opt-in Ragas judge.")

    rows = [
        {
            "user_input": row["question"],
            "retrieved_contexts": row["retrieved_contexts"],
            "response": row["answer"],
            "reference": row["ground_truth"],
        }
        for row in results
        if row["answer"] and not row["blocked"] and not row["error"]
    ]
    if not rows:
        raise RuntimeError("Ragas cannot score this run because it contains no answered questions.")

    evaluation_dataset = EvaluationDataset.from_list(rows)
    evaluator_llm = LangchainLLMWrapper(
        ChatOpenAI(
            model=config.GROQ_MODEL,
            api_key=api_key,
            base_url=config.GROQ_API_BASE,
            temperature=0,
            timeout=config.GROQ_TIMEOUT,
        )
    )
    evaluator_embeddings = HuggingFaceEmbeddings(model=config.EMBED_MODEL_NAME)
    scores = ragas_evaluate(
        dataset=evaluation_dataset,
        metrics=[
            Faithfulness(llm=evaluator_llm),
            LLMContextRecall(llm=evaluator_llm),
            ResponseRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
        ],
    ).to_pandas()
    metric_columns = {
        "faithfulness": "faithfulness",
        "answer_relevance": "answer_relevancy",
        "context_recall": "context_recall",
    }
    metrics: dict[str, float] = {}
    for metric, column in metric_columns.items():
        if column not in scores:
            raise RuntimeError(f"Ragas result omitted the expected {column!r} score")
        values = scores[column].dropna()
        if values.empty:
            raise RuntimeError(f"Ragas returned no valid scores for {column!r}")
        metrics[metric] = round(float(values.mean()), 3)
    return {"scored": len(scores), "metrics": metrics}


def _markdown(report: dict[str, Any]) -> str:
    m = report["metrics"]
    lines = [
        "# Seismic Reporter evaluation report",
        "",
        f"- Generated: {report['generated_at']}",
        f"- Generator: `{report['generator']}` | questions: {report['n_questions']}" 
        f" | answered: {report.get('answered')} | errors: {report.get('error_count')}"
        f" | blocked: {report.get('blocked_count')}",
        f"- k={report['k']} | re-rank={report['rerank']} | guardrails={report['guardrails']}",
        f"- Mean latency: {report['latency_ms']['mean']} ms (p95 {report['latency_ms']['p95']} ms)",
        "",
        "| Metric | Score |",
        "|---|---|",
        f"| Faithfulness | {m['faithfulness']:.3f} |",
        f"| Answer relevance | {m['answer_relevance']:.3f} |",
        f"| Context recall | {m['context_recall']:.3f} |",
        "",
        "## By question type",
        "",
        "| Type | n | Faithfulness | Answer relevance | Context recall |",
        "|---|---|---|---|---|",
    ]
    for kind, row in report["by_type"].items():
        lines.append(
            f"| {kind} | {row['n']} | {row['faithfulness']:.3f} | {row['answer_relevance']:.3f} | {row['context_recall']:.3f} |"
        )
    if report.get("ragas"):
        lines += [
            "",
            "## Ragas judge metrics",
            "",
            f"Scored {report['ragas']['scored']} answered questions.",
            "",
            "| Metric | Score |",
            "|---|---|",
        ]
        lines.extend(
            f"| {metric.replace('_', ' ').title()} | {score:.3f} |"
            for metric, score in report["ragas"]["metrics"].items()
        )
    lines += ["", f"## Failures ({report['failure_count']})", ""]
    if not report["failures"]:
        lines.append("No failures below threshold.")
    else:
        for failure in report["failures"][:20]:
            flag = "blocked" if failure["blocked"] else (failure["error"] or "low score")
            lines.append(
                f"- `{failure['id']}` ({failure['type']}, {flag}): {failure['question']} "
                f"- recall={failure['metrics']['context_recall']}, faithfulness={failure['metrics']['faithfulness']}"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the Seismic Reporter RAG pipeline")
    parser.add_argument("--build-qa", action="store_true", help="regenerate QA pairs from the corpus")
    parser.add_argument("--limit", type=int, default=None, help="number of questions to run")
    parser.add_argument("--generator", choices=["groq", "extractive"], default="extractive")
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--no-guardrails", action="store_true")
    parser.add_argument("--ragas", action="store_true", help="run opt-in LLM-judge metrics (uses Groq tokens)")
    parser.add_argument("--pause", type=float, default=1.0, help="seconds between questions (free-tier rate limits)")
    args = parser.parse_args()

    if args.build_qa:
        pairs = build_qa_pairs(args.limit or 60)
        path = write_qa_pairs(pairs)
        print(f"Wrote {len(pairs)} QA pairs to {path}")

    report = run_eval(
        limit=args.limit,
        generator=args.generator,
        k=args.k,
        use_rerank=False if args.no_rerank else None,
        use_guardrails=False if args.no_guardrails else None,
        pause_seconds=args.pause,
        use_ragas=args.ragas,
    )
    summary = {
        k: report[k]
        for k in ("n_questions", "answered", "error_count", "metrics", "latency_ms", "failure_count")
    }
    if report.get("ragas"):
        summary["ragas"] = report["ragas"]
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
