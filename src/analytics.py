"""Deterministic dataset analytics over the parsed KML corpus.

Hybrid retrieval is great at "find the event that matches this description" but
cannot answer "how many quakes above M5 were there" or "which region had the
most events" - no single document contains the aggregate. These helpers compute
the aggregate from structured metadata and render it as an extra context block,
so numeric questions are answered from data rather than guessed.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

_ANALYTIC_PATTERNS = [
    r"\bhow many\b", r"\bnumber of\b", r"\bcount\b", r"\btotal\b", r"\baverage\b", r"\bmean\b",
    r"\bmedian\b", r"\blargest\b", r"\bbiggest\b", r"\bstrongest\b", r"\bhighest\b",
    r"\bmost\b", r"\bdeadliest\b", r"\bdistribution\b", r"\bstatistics\b", r"\bstats\b",
    r"\bsummary\b", r"\boverview\b", r"\btrend\b", r"\bcompare\b", r"\bbetween\b",
    r"\bper day\b", r"\bthis month\b", r"\bpast month\b", r"\blast month\b", r"\btop \d",
]

_MAG_THRESHOLD_RE = re.compile(
    r"(?:m|magnitude|mag\.?)\s*([0-9]+(?:\.[0-9]+)?)\s*(?:\+|or (?:above|higher|greater|more)|\+|and (?:above|higher))?"
    r"|(?:above|over|greater than|higher than|at least|>=?)\s*(?:m|magnitude)?\s*([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)


def is_analytics_question(question: str) -> bool:
    lowered = (question or "").lower()
    return any(re.search(pattern, lowered) for pattern in _ANALYTIC_PATTERNS)


def extract_min_magnitude(question: str) -> float | None:
    match = _MAG_THRESHOLD_RE.search(question or "")
    if not match:
        return None
    raw = match.group(1) or match.group(2)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if 0 <= value <= 10 else None


def _fmt(value: Any, digits: int = 1, default: str = "n/a") -> str:
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return default


def dataset_summary(docs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate the corpus: counts, extremes, buckets, regions, hazard flags."""
    mags: list[float] = []
    depths: list[float] = []
    regions: Counter[str] = Counter()
    alerts: Counter[str] = Counter()
    events_by_day: Counter[str] = Counter()
    tsunami_events: list[dict[str, Any]] = []
    strongest: dict[str, Any] | None = None
    deepest: dict[str, Any] | None = None
    felt_total = 0

    for doc in docs:
        meta = doc.get("meta") or {}
        mag = meta.get("mag")
        if isinstance(mag, (int, float)):
            mags.append(float(mag))
            if strongest is None or float(mag) > float(strongest["meta"].get("mag") or -1):
                strongest = doc
        depth = meta.get("depth_km")
        if isinstance(depth, (int, float)):
            depths.append(float(depth))
            if deepest is None or float(depth) > float(deepest["meta"].get("depth_km") or -1):
                deepest = doc
        if meta.get("region"):
            regions[meta["region"]] += 1
        if meta.get("alert"):
            alerts[meta["alert"]] += 1
        if meta.get("tsunami"):
            tsunami_events.append(doc)
        if isinstance(meta.get("felt_reports"), int):
            felt_total += int(meta["felt_reports"])
        if meta.get("time_utc"):
            events_by_day[meta["time_utc"][:10]] += 1

    buckets = {"M < 2.5": 0, "M 2.5-3.9": 0, "M 4.0-4.9": 0, "M 5.0-5.9": 0, "M 6.0+": 0}
    for mag in mags:
        if mag < 2.5:
            buckets["M < 2.5"] += 1
        elif mag < 4.0:
            buckets["M 2.5-3.9"] += 1
        elif mag < 5.0:
            buckets["M 4.0-4.9"] += 1
        elif mag < 6.0:
            buckets["M 5.0-5.9"] += 1
        else:
            buckets["M 6.0+"] += 1

    days = sorted(events_by_day)
    return {
        "doc_count": len(docs),
        "with_magnitude": len(mags),
        "max_magnitude": max(mags) if mags else None,
        "mean_magnitude": (sum(mags) / len(mags)) if mags else None,
        "mean_depth_km": (sum(depths) / len(depths)) if depths else None,
        "count_m5_plus": sum(1 for m in mags if m >= 5.0),
        "count_m6_plus": sum(1 for m in mags if m >= 6.0),
        "count_m4_plus": sum(1 for m in mags if m >= 4.0),
        "count_shallow_lt70": sum(1 for d in depths if d < 70),
        "buckets": buckets,
        "top_regions": regions.most_common(8),
        "alerts": dict(alerts),
        "felt_reports_total": felt_total,
        "tsunami_flagged": len(tsunami_events),
        "strongest": _event_line(strongest) if strongest else None,
        "deepest": _event_line(deepest) if deepest else None,
        "first_day": days[0] if days else None,
        "last_day": days[-1] if days else None,
        "events_by_day": dict(sorted(events_by_day.items())),
    }


def _event_line(doc: dict[str, Any] | None) -> str:
    if not doc:
        return ""
    meta = doc.get("meta") or {}
    return (
        f"{meta.get('title') or doc.get('id')} | magnitude {_fmt(meta.get('mag'))} | "
        f"depth {_fmt(meta.get('depth_km'))} km | {meta.get('time_utc')} | {meta.get('url')}"
    )


def format_summary(summary: dict[str, Any]) -> str:
    """Render the summary as a compact context block for the LLM prompt."""
    top_regions = ", ".join(f"{name} ({count})" for name, count in summary["top_regions"][:6])
    buckets = ", ".join(f"{label}: {count}" for label, count in summary["buckets"].items())
    lines = [
        "DATASET STATISTICS (computed from the full feed, not from a single document)",
        f"Window: {summary['first_day']} to {summary['last_day']}",
        f"Total events: {summary['doc_count']}",
        f"Events with a reported magnitude: {summary['with_magnitude']}",
        f"Magnitude distribution: {buckets}",
        f"Events M4.0+: {summary['count_m4_plus']} | M5.0+: {summary['count_m5_plus']} | M6.0+: {summary['count_m6_plus']}",
        f"Mean magnitude: {_fmt(summary['mean_magnitude'], 2)} | max magnitude: {_fmt(summary['max_magnitude'])}",
        f"Mean depth: {_fmt(summary['mean_depth_km'])} km | events shallower than 70 km: {summary['count_shallow_lt70']}",
        f"Strongest event: {summary['strongest']}",
        f"Deepest event: {summary['deepest']}",
        f"Most active regions: {top_regions}",
        f"PAGER alert counts: {summary['alerts'] or 'none issued'}",
        f"Tsunami-flagged events: {summary['tsunami_flagged']}",
        f"Total DYFI felt reports: {summary['felt_reports_total']}",
    ]
    return "\n".join(lines)


def filtered_docs(docs: list[dict[str, Any]], min_mag: float | None = None) -> list[dict[str, Any]]:
    if min_mag is None:
        return docs
    return [
        doc
        for doc in docs
        if isinstance((doc.get("meta") or {}).get("mag"), (int, float))
        and float(doc["meta"]["mag"]) >= min_mag
    ]


_COUNT_RE = re.compile(r"\bhow many\b|\bnumber of\b|\bcount\b|\btotal\b", re.IGNORECASE)
_REGION_RE = re.compile(r"\b(most|highest number of|largest number of)\b.*\bearthquakes?\b|\bearthquakes?\b.*\bby region\b", re.IGNORECASE)
_SUPERLATIVE_RE = re.compile(r"\b(strongest|largest|biggest|most powerful|greatest|highest magnitude)\b", re.IGNORECASE)
_WEAKEST_RE = re.compile(r"\b(smallest|weakest|lowest magnitude)\b", re.IGNORECASE)
_DEEPEST_RE = re.compile(r"\bdeepest\b", re.IGNORECASE)
_SHALLOWEST_RE = re.compile(r"\bshallowest\b", re.IGNORECASE)
_TSUNAR_RE = re.compile(r"\btsunami", re.IGNORECASE)
_FELT_RE = re.compile(r"\bfelt reports?\b|\bdyfi\b", re.IGNORECASE)


def _place_terms(question: str) -> list[str]:
    from .retrieval import _QUERY_FILLER, tokenize

    return [t for t in tokenize(question) if t not in _QUERY_FILLER]


def _place_score(doc: dict[str, Any], terms: list[str]) -> int:
    if not terms:
        return 0
    meta = doc.get("meta") or {}
    haystack = f"{meta.get('place', '')} {meta.get('region', '')} {meta.get('title', '')}".lower()
    return sum(1 for term in terms if term in haystack)


def _matches_place(doc: dict[str, Any], terms: list[str]) -> bool:
    return _place_score(doc, terms) > 0 if terms else True


def _narrow_by_place(pool: list[dict[str, Any]], terms: list[str]) -> list[dict[str, Any]]:
    """Keep the events that match the most place words; ignore question noise."""
    if not terms or not pool:
        return pool
    scored = [(d, _place_score(d, terms)) for d in pool]
    best = max(score for _d, score in scored)
    if best == 0:
        return pool
    return [d for d, score in scored if score == best]


def _event_answer(doc: dict[str, Any], label: str, place_phrase: str) -> dict[str, Any]:
    meta = doc.get("meta") or {}
    parts = [
        f"The {label}{place_phrase} was {meta.get('title')}",
        f"recorded on {meta.get('time_utc')}",
        f"at a depth of {_fmt(meta.get('depth_km'))} km",
        f"(event id {doc.get('id')}",
    ]
    answer = ", ".join(parts[:2]) + ", " + parts[2] + " " + parts[3] + ")"
    if meta.get("alert"):
        answer += f". The PAGER alert level was {meta['alert']}."
    else:
        answer += "."
    return {
        "answer": answer,
        "kind": label,
        "relevant_ids": [doc.get("id")],
        "evidence": [meta.get("title") or "", _fmt(meta.get("depth_km")), meta.get("time_utc") or ""],
    }


def answer_question(docs: list[dict[str, Any]], question: str) -> dict[str, Any] | None:
    """Answer counting / ranking questions deterministically from metadata.

    LLMs are unreliable at aggregation over a retrieved window (they answer
    "5" when the corpus contains 171 M5+ events). These questions are computed
    in code instead, so the number cannot be hallucinated.
    """
    if not docs:
        return None
    summary = dataset_summary(docs)
    places = _place_terms(question)
    place_phrase = f" in {' '.join(p.capitalize() for p in places)}" if places else ""

    if _SUPERLATIVE_RE.search(question) or _WEAKEST_RE.search(question):
        descending = bool(_SUPERLATIVE_RE.search(question))
        pool = _narrow_by_place(
            [d for d in docs if isinstance((d.get("meta") or {}).get("mag"), (int, float))], places
        )
        if not pool:
            return None
        best = sorted(pool, key=lambda d: float(d["meta"]["mag"]), reverse=descending)[0]
        label = "strongest earthquake" if descending else "weakest earthquake"
        return _event_answer(best, label, place_phrase)

    if _DEEPEST_RE.search(question) or _SHALLOWEST_RE.search(question):
        descending = bool(_DEEPEST_RE.search(question))
        pool = _narrow_by_place(
            [d for d in docs if isinstance((d.get("meta") or {}).get("depth_km"), (int, float))], places
        )
        if not pool:
            return None
        best = sorted(pool, key=lambda d: float(d["meta"]["depth_km"]), reverse=descending)[0]
        label = "deepest earthquake" if descending else "shallowest earthquake"
        return _event_answer(best, label, place_phrase)

    specific_mag = extract_min_magnitude(question)
    if _TSUNAR_RE.search(question) and not _COUNT_RE.search(question) and specific_mag is not None:
        pool = _narrow_by_place(
            [
                d for d in docs
                if isinstance((d.get("meta") or {}).get("mag"), (int, float))
                and abs(float(d["meta"]["mag"]) - specific_mag) <= 0.15
            ],
            places,
        )
        if pool:
            event = max(pool, key=lambda d: d["meta"].get("felt_reports") or 0)
            meta = event["meta"]
            flag = "yes" if meta.get("tsunami") else "no"
            depth = _fmt(meta.get("depth_km"))
            return {
                "answer": f"For the M{_fmt(meta.get('mag'))} earthquake at {meta.get('place')} "
                          f"({event['id']}, {meta.get('time_utc')}, depth {depth} km) the Tsunami flag is: {flag}.",
                "kind": "tsunami_check",
                "relevant_ids": [event["id"]],
                "evidence": ["Tsunami flag: " + flag, meta.get("time_utc") or ""],
            }

    if _REGION_RE.search(question) or re.search(r"\bmost\b.*\b(earthquakes?|quakes?|events)\b", question, re.I):
        region, count = summary["top_regions"][0]
        runners = ", ".join(f"{name} ({n})" for name, n in summary["top_regions"][1:4])
        return {
            "answer": f"{region} recorded the most earthquakes with {count} events, ahead of {runners}.",
            "kind": "top_region",
            "relevant_ids": [],
            "evidence": [region, str(count)],
        }

    if _COUNT_RE.search(question):
        if _TSUNAR_RE.search(question):
            return {
                "answer": f"{summary['tsunami_flagged']} events in the feed carry a tsunami flag "
                          f"({summary['first_day']} to {summary['last_day']}, {summary['doc_count']} events total).",
                "kind": "count_tsunami",
                "relevant_ids": [],
                "evidence": [f"Tsunami-flagged events: {summary['tsunami_flagged']}"],
            }
        if _FELT_RE.search(question):
            return {
                "answer": f"The feed reports {summary['felt_reports_total']} DYFI felt reports in total "
                          f"across {summary['doc_count']} events.",
                "kind": "count_felt",
                "relevant_ids": [],
                "evidence": [f"Total DYFI felt reports: {summary['felt_reports_total']}"],
            }
        depth_cmp = re.search(r"(shallower|deeper|below|above)\s*(?:than)?\s*(\d+(?:\.\d+)?)\s*km", question, re.I)
        if depth_cmp:
            threshold = float(depth_cmp.group(2))
            shallow = depth_cmp.group(1).lower() in ("shallower", "below")
            depths = [
                float(d["meta"]["depth_km"])
                for d in docs
                if isinstance((d.get("meta") or {}).get("depth_km"), (int, float))
            ]
            count = sum(1 for value in depths if value < threshold) if shallow else sum(
                1 for value in depths if value >= threshold
            )
            relation = "shallower than" if shallow else "deeper than or equal to"
            return {
                "answer": f"{count} earthquakes between {summary['first_day']} and {summary['last_day']} were "
                          f"{relation} {threshold:g} km (out of {summary['doc_count']} events).",
                "kind": "count_depth",
                "relevant_ids": [],
                "evidence": [f"{count}", f"{threshold:g}"],
            }

        min_mag = extract_min_magnitude(question)
        if min_mag is not None:
            subset = filtered_docs(docs, min_mag)
            count = len(subset)
            return {
                "answer": f"There were {count} earthquakes of magnitude {min_mag:g} or higher between "
                          f"{summary['first_day']} and {summary['last_day']}.",
                "kind": "count_magnitude",
                "relevant_ids": [d["id"] for d in subset[:5]],
                "evidence": [f"count {count}", f"{min_mag:g}"],
            }
        return {
            "answer": f"The feed contains {summary['doc_count']} earthquakes from "
                      f"{summary['first_day']} to {summary['last_day']}, {summary['count_m5_plus']} of them "
                      f"at magnitude 5.0 or higher.",
            "kind": "count_total",
            "relevant_ids": [],
            "evidence": [str(summary["doc_count"]), str(summary["count_m5_plus"])],
        }

    return None


def build_context(docs: list[dict[str, Any]], question: str) -> str | None:
    """Return a stats block when the question is aggregate, else ``None``."""
    if not is_analytics_question(question):
        return None
    min_mag = extract_min_magnitude(question)
    subset = filtered_docs(docs, min_mag)
    if not subset:
        return None
    header = f"Filtered to events with magnitude >= {min_mag:g}\n" if min_mag is not None else ""
    return header + format_summary(dataset_summary(subset))
