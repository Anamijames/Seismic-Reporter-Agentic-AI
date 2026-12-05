"""Refresh-strategy tests: full rebuild vs incremental append vs no-op."""
from src import kml_feed, rag


def _doc(event_id: str, mag: float = 5.0) -> dict:
    return {
        "id": event_id,
        "text": f"Earthquake {event_id}: M {mag}",
        "search_text": f"Earthquake {event_id}: M {mag}",
        "meta": {"id": event_id, "mag": mag, "place": "Somewhere", "region": "Somewhere"},
    }


def _patch(monkeypatch, feed_docs, existing_docs, index_ready=True):
    calls: list[str] = []
    monkeypatch.setattr(kml_feed, "build_documents", lambda prefer_live=True: (
        feed_docs,
        {"source": "local", "feed_updated": "2026-12-05 04:12:40", "doc_count": len(feed_docs)},
    ))
    monkeypatch.setattr(kml_feed, "load_docs_jsonl", lambda path=None: existing_docs)
    monkeypatch.setattr(rag, "_index_files_exist", lambda: index_ready)
    monkeypatch.setattr(rag, "index_matches_document_count", lambda doc_count: True)
    monkeypatch.setattr(rag, "build_index", lambda docs, provenance=None: calls.append("full"))
    monkeypatch.setattr(rag, "append_to_index", lambda new_docs, provenance=None: calls.append(
        f"incremental:{len(new_docs)}"
    ))
    return calls


def test_refresh_builds_full_index_when_missing(monkeypatch):
    calls = _patch(monkeypatch, [_doc("a")], [], index_ready=False)

    result = rag.refresh_index()

    assert calls == ["full"]
    assert result["mode"] == "full"
    assert result["refreshed"] is True


def test_refresh_appends_only_new_events(monkeypatch):
    feed = [_doc("a"), _doc("b"), _doc("c")]
    calls = _patch(monkeypatch, feed, [_doc("a")])

    result = rag.refresh_index()

    assert calls == ["incremental:2"]
    assert result["mode"] == "incremental"
    assert result["added"] == 2


def test_refresh_is_noop_when_feed_is_unchanged(monkeypatch):
    feed = [_doc("a")]
    calls = _patch(monkeypatch, feed, [_doc("a")])

    monkeypatch.setattr(rag, "_manifest", lambda: {"provenance": {"feed_updated": "2026-12-05 04:12:40"}})
    result = rag.refresh_index()

    assert calls == []
    assert result["mode"] == "none"
    assert result["refreshed"] is False


def test_refresh_rebuilds_fully_when_events_leave_the_window(monkeypatch):
    feed = [_doc("a")]
    calls = _patch(monkeypatch, feed, [_doc("a"), _doc("old")])

    result = rag.refresh_index()

    assert calls == ["full"]
    assert result["removed"] == 1


def test_refresh_rebuilds_when_persisted_index_does_not_match_documents(monkeypatch):
    calls = _patch(monkeypatch, [_doc("a")], [_doc("a"), _doc("b")])
    monkeypatch.setattr(rag, "index_matches_document_count", lambda doc_count: False)

    result = rag.refresh_index()

    assert calls == ["full"]
    assert result["mode"] == "full"
