"""Backwards-compatible ingestion entry point.

The corpus is now built from the USGS KML feed (``all_month_age.kml`` locally or
the live feed it points at) instead of the ad-hoc GeoJSON fetch. Existing imports
such as ``from src.ingest import run_ingest`` keep working.
"""
from __future__ import annotations

from .kml_feed import (  # noqa: F401
    build_documents,
    load_kml_text,
    parse_kml,
    run_ingest,
    save_docs_jsonl,
)


def fetch_usgs_past_days(days: int | None = None) -> dict:
    """Deprecated: kept for compatibility, returns the parsed feed as documents."""
    docs, provenance = build_documents()
    return {"documents": docs, "provenance": provenance, "requested_days": days}


def to_documents(payload: dict) -> list[dict]:
    """Deprecated shim around :func:`kml_feed.parse_kml` output."""
    if isinstance(payload, dict) and "documents" in payload:
        return payload["documents"]
    return parse_kml(payload) if isinstance(payload, str) else []


if __name__ == "__main__":
    path, count = run_ingest()
    print(f"Wrote {count} KML earthquake documents to {path}")
