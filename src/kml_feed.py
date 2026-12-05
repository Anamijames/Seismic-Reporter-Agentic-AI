"""Turn the USGS KML earthquake feed into clean, structured, retrievable documents.

The previous ingestion path used the GeoJSON API and wrote raw epoch
milliseconds plus ``None`` strings into the document text, which is why
retrieval and answers looked wrong. This module parses the KML the repo already
ships (``all_month_age.kml``) *and* the live USGS KML endpoint that the file
points at, so the corpus stays realtime and up to date.

Each Placemark carries: magnitude, place, UTC time, depth, coordinates, PAGER
alert level, ShakeMap intensity, DYFI reports and the tsunami flag. Those are
normalised into a readable document plus a structured ``meta`` block that the
analytics layer and the UI can aggregate without parsing prose again.
"""
from __future__ import annotations

import html
import io
import json
import os
import re
import time
from datetime import datetime, timezone
from typing import Any, Iterable

import requests
import xml.etree.ElementTree as ET

from . import config
from .index_lock import serialize_index_access

KML_NS = "{http://www.opengis.net/kml/2.2}"

_TIME_RE = re.compile(r"<dt>Time</dt>\s*<dd>([^<]+)</dd>")
_LOCATION_RE = re.compile(r"<dt>Location</dt>\s*<dd>([^<]+)</dd>")
_DEPTH_RE = re.compile(r"<dt>Depth</dt>\s*<dd>(-?[\d.]+)\s*km")
_PAGER_RE = re.compile(r'pager-(green|yellow|orange|red)[^>]*>\s*PAGER', re.IGNORECASE)
_SHAKEMAP_RE = re.compile(r'mmi-([IVX]+)"[^>]*>\s*ShakeMap', re.IGNORECASE)
_DYFI_REPORTS_RE = re.compile(r"maximum reported intensity \((\d+) reports?\)", re.IGNORECASE)
_DYFI_INTENSITY_RE = re.compile(r'mmi-([IVX]+)"[^>]*title="Did You Feel It', re.IGNORECASE)
_TITLE_RE = re.compile(
    r"^\s*M\s*(-?\d+(?:\.\d+)?|\?)(?:\s+([A-Za-z][A-Za-z ]*?))?\s*-\s*(.+?)\s*$"
)
_UPDATED_RE = re.compile(r"Updated\s+(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\s*UTC")
_CITY_RE = re.compile(r"^\s*([\d.]+)\s*km\s+(.+?)\s+of\s+(.+?)\s*$", re.IGNORECASE)
_COORD_DEG_RE = re.compile(r"(-?[\d.]+)&deg;([NSEW])")


# --- Feed acquisition --------------------------------------------------------
def fetch_live_kml(url: str | None = None, timeout: int | None = None) -> str:
    """Download the live USGS KML feed."""
    url = url or config.KML_SOURCE_URL
    timeout = timeout or config.KML_FETCH_TIMEOUT
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"Failed to fetch live USGS KML feed: {exc}") from exc
    return resp.text


def feed_stamp(url: str | None = None, timeout: int | None = None) -> str | None:
    """Read just the feed's ``Updated`` stamp (streams the first few KB only)."""
    url = url or config.KML_SOURCE_URL
    try:
        with requests.get(url, stream=True, timeout=timeout or config.KML_FETCH_TIMEOUT) as resp:
            resp.raise_for_status()
            head = b""
            for chunk in resp.iter_content(chunk_size=2048):
                head += chunk
                if len(head) > 8192:
                    break
        return parse_updated(head.decode("utf-8", errors="replace"))
    except (requests.RequestException, OSError):
        return None


def cache_kml(text: str, path: str | None = None) -> str:
    """Persist the newest feed so later runs work offline."""
    path = path or config.KML_CACHE_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.{os.getpid()}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.replace(tmp_path, path)
    return path


def load_kml_text(prefer_live: bool = True) -> tuple[str, dict[str, Any]]:
    """Return ``(kml_text, provenance)`` using live feed, cache, then bundled file.

    ``KML_SOURCE_MODE`` controls the preference order:
    ``auto`` (live -> cache -> local), ``live`` (live only), ``local`` (file only).
    """
    mode = (config.KML_SOURCE_MODE or "auto").lower()
    attempts: list[tuple[str, str]] = []

    if mode == "local":
        attempts = [("local", config.KML_LOCAL_PATH)]
    elif mode == "live":
        attempts = [("live", config.KML_SOURCE_URL)]
    else:
        attempts = [
            ("live", config.KML_SOURCE_URL),
            ("cache", config.KML_CACHE_PATH),
            ("local", config.KML_LOCAL_PATH),
        ]

    errors: list[str] = []
    for kind, target in attempts:
        try:
            if kind == "live":
                text = fetch_live_kml(target)
                try:
                    cache_kml(text)
                except OSError:
                    pass
            elif os.path.exists(target):
                with open(target, "r", encoding="utf-8", errors="replace") as handle:
                    text = handle.read()
            else:
                continue
            if "<Placemark" not in text:
                errors.append(f"{kind}: no placemarks found")
                continue
            return text, {
                "source": kind,
                "target": target,
                "loaded_at": int(time.time()),
                "feed_updated": parse_updated(text),
            }
        except (RuntimeError, OSError) as exc:
            errors.append(f"{kind}: {exc}")

    raise RuntimeError("No usable earthquake KML feed available. " + " | ".join(errors))


# --- KML parsing -------------------------------------------------------------
def parse_updated(text: str) -> str | None:
    """Extract the feed's ``Updated ... UTC`` stamp from the Document description."""
    match = _UPDATED_RE.search(text[:4000])
    return match.group(1) if match else None


def _text(elem: ET.Element | None) -> str:
    if elem is None or elem.text is None:
        return ""
    return elem.text.strip()


def _parse_time(raw: str) -> tuple[str | None, int | None]:
    raw = (raw or "").strip()
    if not raw:
        return None, None
    for fmt in ("%Y-%m-%d %H:%M:%S UTC", "%Y-%m-%d %H:%M:%S"):
        try:
            dt = datetime.strptime(raw, fmt).replace(tzinfo=timezone.utc)
            return dt.strftime("%Y-%m-%d %H:%M:%S UTC"), int(dt.timestamp())
        except ValueError:
            continue
    return raw, None


def _coord_string(lat: float | None, lon: float | None) -> str:
    if lat is None or lon is None:
        return "unknown"
    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"
    return f"{abs(lat):.3f}\u00b0{ns}, {abs(lon):.3f}\u00b0{ew}"


def _region(place: str) -> str:
    if not place:
        return "unknown"
    parts = [p.strip() for p in place.split(",") if p.strip()]
    return parts[-1] if parts else place


def _parse_placemark(elem: ET.Element) -> dict[str, Any] | None:
    event_id = elem.get("id")
    title = html.unescape(_text(elem.find(f"{KML_NS}name")))
    description = _text(elem.find(f"{KML_NS}description"))
    if not event_id or not title:
        return None

    mag: float | None = None
    place = ""
    title_match = _TITLE_RE.match(title)
    event_type = "earthquake"
    if title_match:
        try:
            mag = float(title_match.group(1))
        except ValueError:
            mag = None
        if title_match.group(2):
            event_type = title_match.group(2).strip().lower()
        place = title_match.group(3)
    if not place:
        place = title

    depth_km: float | None = None
    depth_match = _DEPTH_RE.search(description)
    if depth_match:
        try:
            depth_km = float(depth_match.group(1))
        except ValueError:
            depth_km = None

    time_match = _TIME_RE.search(description)
    time_utc, time_epoch = _parse_time(time_match.group(1) if time_match else "")

    point = elem.find(f"{KML_NS}Point")
    lon = lat = None
    point_depth: float | None = None
    if point is not None:
        raw_coords = _text(point.find(f"{KML_NS}coordinates"))
        if raw_coords:
            bits = [b.strip() for b in raw_coords.split(",")]
            try:
                lon = float(bits[0])
                lat = float(bits[1])
                if len(bits) > 2 and bits[2]:
                    point_depth = float(bits[2])
            except (ValueError, IndexError):
                lon = lat = None
    if lat is None or lon is None:
        look_at = elem.find(f"{KML_NS}LookAt")
        if look_at is not None:
            try:
                lat = float(_text(look_at.find(f"{KML_NS}latitude")))
                lon = float(_text(look_at.find(f"{KML_NS}longitude")))
            except (TypeError, ValueError):
                pass

    pager = _PAGER_RE.search(description)
    shakemap = _SHAKEMAP_RE.search(description)
    dyfi_reports = _DYFI_REPORTS_RE.search(description)
    dyfi_intensity = _DYFI_INTENSITY_RE.search(description)
    tsunami = 1 if ("tsunami" in description.lower() and "tsunami-wave-warning" in description) else 0

    meta = {
        "id": event_id,
        "title": title,
        "event_type": event_type,
        "place": place,
        "region": _region(place),
        "mag": mag,
        "depth_km": depth_km if depth_km is not None else point_depth,
        "time_utc": time_utc,
        "time_epoch": time_epoch,
        "lat": lat,
        "lon": lon,
        "coordinates": _coord_string(lat, lon),
        "alert": pager.group(1).lower() if pager else None,
        "mmi": shakemap.group(1).upper() if shakemap else None,
        "felt_reports": int(dyfi_reports.group(1)) if dyfi_reports else None,
        "felt_intensity": dyfi_intensity.group(1).upper() if dyfi_intensity else None,
        "tsunami": tsunami,
        "url": f"https://earthquake.usgs.gov/earthquakes/eventpage/{event_id}",
        "source": "USGS KML feed",
    }
    return meta


def _document_text(meta: dict[str, Any]) -> str:
    mag = meta.get("mag")
    mag_line = f"{mag:.1f}" if isinstance(mag, (int, float)) else "unknown"
    depth = meta.get("depth_km")
    depth_line = f"{depth:.1f} km" if isinstance(depth, (int, float)) else "unknown"
    lines = [
        f"{meta.get('event_type', 'earthquake').title()} {meta['id']}: {meta['title']}",
        f"Magnitude: {mag_line}",
        f"Location: {meta['place']} ({meta['coordinates']})",
        f"Region: {meta['region']}",
        f"Time: {meta.get('time_utc') or 'unknown'}",
        f"Depth: {depth_line}",
        f"PAGER alert level: {meta.get('alert') or 'not issued'}",
        f"ShakeMap max intensity: {meta.get('mmi') or 'not issued'}",
        f"DYFI felt reports: {meta.get('felt_reports') if meta.get('felt_reports') is not None else 'none reported'}"
        + (f" (max intensity {meta['felt_intensity']})" if meta.get("felt_intensity") else ""),
        f"Tsunami flag: {'yes' if meta.get('tsunami') else 'no'}",
        f"Details: {meta['url']}",
    ]
    return "\n".join(lines)


def _search_text(meta: dict[str, Any], document: str) -> str:
    mag = meta.get("mag")
    extras = [meta["region"], meta["place"], "earthquake quake seismic tremor"]
    if isinstance(mag, (int, float)):
        extras.append(f"magnitude {mag:g} M{mag:g}")
    if meta.get("alert"):
        extras.append(f"pager {meta['alert']} alert")
    if meta.get("tsunami"):
        extras.append("tsunami warning")
    if meta.get("mmi"):
        extras.append(f"shakemap intensity {meta['mmi']}")
    return document + "\n" + " | ".join(x for x in extras if x)


def parse_kml(text: str, max_docs: int | None = None) -> list[dict[str, Any]]:
    """Parse KML text into document dicts: ``{id, text, meta, search_text}``."""
    max_docs = max_docs if max_docs is not None else config.MAX_DOCS
    docs: list[dict[str, Any]] = []
    seen: set[str] = set()
    try:
        root = ET.parse(io.StringIO(text)).getroot()
    except ET.ParseError as exc:
        raise RuntimeError(f"Invalid KML feed: {exc}") from exc

    for elem in root.iter(f"{KML_NS}Placemark"):
        meta = _parse_placemark(elem)
        if meta is None or meta["id"] in seen:
            continue
        seen.add(meta["id"])
        document = _document_text(meta)
        docs.append(
            {
                "id": meta["id"],
                "text": document,
                "meta": meta,
                "search_text": _search_text(meta, document),
            }
        )
        if max_docs and len(docs) >= max_docs:
            break
    return docs


def build_documents(prefer_live: bool = True) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch + parse the newest feed and return documents with provenance."""
    text, provenance = load_kml_text(prefer_live=prefer_live)
    started = time.time()
    docs = parse_kml(text)
    provenance.update(
        {
            "doc_count": len(docs),
            "parse_seconds": round(time.time() - started, 3),
        }
    )
    if not docs:
        raise RuntimeError("KML feed parsed but produced no earthquake documents")
    return docs, provenance


# --- Persistence -------------------------------------------------------------
@serialize_index_access
def save_docs_jsonl(docs: Iterable[dict[str, Any]], path: str | None = None) -> str:
    """Write documents atomically so readers never see a half-written corpus."""
    path = path or config.DOCS_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.{os.getpid()}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        for doc in docs:
            handle.write(json.dumps(doc, ensure_ascii=False) + "\n")
    os.replace(tmp_path, path)
    return path


def load_docs_jsonl(path: str | None = None) -> list[dict[str, Any]]:
    path = path or config.DOCS_PATH
    docs: list[dict[str, Any]] = []
    if not os.path.exists(path):
        return docs
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                docs.append(json.loads(line))
    return docs


def run_ingest(prefer_live: bool = True) -> tuple[str, int]:
    """Backwards-compatible entry point: build docs from KML and persist them."""
    docs, provenance = build_documents(prefer_live=prefer_live)
    path = save_docs_jsonl(docs)
    return path, len(docs)


if __name__ == "__main__":
    path, count = run_ingest()
    print(f"Wrote {count} earthquake documents to {path}")
