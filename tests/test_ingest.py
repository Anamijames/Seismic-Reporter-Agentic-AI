"""Ingestion + analytics tests: the KML feed must produce real, structured data."""
import xml.etree.ElementTree as ET

from src import analytics, kml_feed


def test_parse_kml_produces_structured_documents(kml_text):
    docs = kml_feed.parse_kml(kml_text, max_docs=200)

    assert docs, "expected documents from the KML feed"
    doc = docs[0]
    meta = doc["meta"]
    assert meta["id"]
    assert isinstance(meta["mag"], float)
    assert meta["place"]
    assert meta["time_utc"] and meta["time_utc"].endswith("UTC")
    assert meta["time_epoch"] and meta["time_epoch"] > 1_600_000_000
    assert isinstance(meta["depth_km"], float)
    assert meta["url"].endswith(meta["id"])


def test_document_text_is_human_readable_and_has_no_none_strings(sample_docs):
    doc = max((d for d in sample_docs if d["meta"]["mag"] is not None), key=lambda d: d["meta"]["mag"])
    text = doc["text"]

    assert f"Magnitude: {doc['meta']['mag']:.1f}" in text
    assert "None" not in text
    assert "Time: " in text and "Depth: " in text
    assert not text.startswith("id:")


def test_documents_are_deduplicated(sample_docs):
    ids = [d["id"] for d in sample_docs]
    assert len(ids) == len(set(ids))


def test_analytics_summary_is_consistent(sample_docs):
    summary = analytics.dataset_summary(sample_docs)

    assert summary["doc_count"] == len(sample_docs)
    assert summary["max_magnitude"] == max(d["meta"]["mag"] for d in sample_docs if d["meta"]["mag"] is not None)
    assert summary["count_m5_plus"] <= summary["count_m4_plus"]
    assert sum(summary["buckets"].values()) == summary["with_magnitude"]
    assert summary["top_regions"]


def test_aggregate_question_detection_and_magnitude_filter(sample_docs):
    assert analytics.is_analytics_question("How many earthquakes were above magnitude 5 this month?")
    assert not analytics.is_analytics_question("Did the Alaska earthquake cause a tsunami?")
    assert analytics.extract_min_magnitude("how many quakes above magnitude 4.5?") == 4.5

    block = analytics.build_context(sample_docs, "How many earthquakes of magnitude 6 or higher occurred?")
    assert block is not None
    assert "M6.0+" in block
    assert "Filtered to events with magnitude >= 6" in block


def test_answer_question_computes_counts_and_extremes(sample_docs):
    count = analytics.answer_question(sample_docs, "How many earthquakes above magnitude 3 occurred?")
    expected = sum(1 for d in sample_docs if (d["meta"].get("mag") or -1) >= 3)
    assert count is not None and count["kind"] == "count_magnitude"
    assert f"{expected} earthquakes" in count["answer"]

    strongest = analytics.answer_question(sample_docs, "Which was the strongest earthquake?")
    best = max(d["meta"]["mag"] for d in sample_docs if d["meta"]["mag"] is not None)
    assert strongest is not None and f"{best:g}" in strongest["answer"]
    assert strongest["relevant_ids"] == [strongest["relevant_ids"][0]]

    region = analytics.answer_question(sample_docs, "Which region had the most earthquakes?")
    assert region is not None and region["kind"] == "top_region"

    assert analytics.answer_question(sample_docs, "Did Attu Station shake?") is None


def test_run_ingest_writes_documents(tmp_path):
    from src import config

    original = config.DOCS_PATH
    config.DOCS_PATH = str(tmp_path / "docs.jsonl")
    try:
        path, count = kml_feed.run_ingest()
    finally:
        config.DOCS_PATH = original

    assert count > 0
    with open(path, "r", encoding="utf-8") as handle:
        assert handle.readline().strip().startswith("{")


def test_parser_handles_negative_magnitude_depth_and_event_type():
    placemark = ET.fromstring(
        '<Placemark xmlns="http://www.opengis.net/kml/2.2" id="us-test">'
        "<name>M -0.5 Explosion - 5 km west of Test City</name>"
        "<description><![CDATA[<dt>Depth</dt><dd>-0.72 km</dd>]]></description>"
        "</Placemark>"
    )

    meta = kml_feed._parse_placemark(placemark)

    assert meta is not None
    assert meta["mag"] == -0.5
    assert meta["event_type"] == "explosion"
    assert meta["place"] == "5 km west of Test City"
    assert meta["depth_km"] == -0.72
