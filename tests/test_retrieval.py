"""Retrieval tests: BM25, RRF and hybrid ranking without loading neural models."""
import numpy as np

from src import retrieval


CORPUS = [
    {
        "id": "us1",
        "text": "Earthquake us1: M 7.4 - 295 km ESE of Attu Station, Alaska\nMagnitude: 7.4\nRegion: Alaska\nTsunami flag: yes",
        "meta": {"mag": 7.4, "place": "295 km ESE of Attu Station, Alaska", "region": "Alaska", "depth_km": 10.0},
    },
    {
        "id": "nc2",
        "text": "Earthquake nc2: M 1.1 - 3 km SE of The Geysers, CA\nMagnitude: 1.1\nRegion: CA\nTsunami flag: no",
        "meta": {"mag": 1.1, "place": "3 km SE of The Geysers, CA", "region": "CA", "depth_km": 2.7},
    },
    {
        "id": "ak3",
        "text": "Earthquake ak3: M 4.2 - 30 km N of Anchorage, Alaska\nMagnitude: 4.2\nRegion: Alaska\nTsunami flag: no",
        "meta": {"mag": 4.2, "place": "30 km N of Anchorage, Alaska", "region": "Alaska", "depth_km": 40.0},
    },
]


def test_bm25_prefers_keyword_match():
    index = retrieval.BM25Index.build([doc["text"] for doc in CORPUS])
    scores = index.scores("Attu Station Alaska")

    assert scores.shape == (3,)
    assert int(np.argmax(scores)) == 0
    assert scores[1] < scores[0]


def test_bm25_round_trip_preserves_scores():
    index = retrieval.BM25Index.build([doc["text"] for doc in CORPUS])
    restored = retrieval.BM25Index.from_dict(index.to_dict())

    np.testing.assert_allclose(index.scores("Anchorage"), restored.scores("Anchorage"))


def test_rrf_rewards_agreement_between_rankings():
    fused = retrieval.reciprocal_rank_fusion([[(1, 0.1), (0, 0.9)], [(1, 3.0), (2, 1.0)]])

    assert fused[0][0] == 1  # appears high in both lists
    assert fused[0][1] > fused[1][1]


def test_lexical_rerank_fallback_orders_by_coverage(monkeypatch):
    monkeypatch.setattr(retrieval, "get_reranker", lambda: None)

    order, mode = retrieval.rerank("M 7.4 Attu Alaska", CORPUS, top_n=2, enabled=True)

    assert mode == "lexical-fallback"
    assert order == [0, 2]


def test_hybrid_search_fuses_dense_and_bm25(monkeypatch):
    bundle = retrieval.RetrievalBundle(index=None, docs=CORPUS, bm25=retrieval.BM25Index.build([d["text"] for d in CORPUS]), manifest={})

    monkeypatch.setattr(retrieval, "semantic_search", lambda b, q, limit: [(2, 0.1), (0, 0.4)])
    monkeypatch.setattr(retrieval, "get_reranker", lambda: None)

    result = retrieval.hybrid_search("Attu Station Alaska", k=2, bundle=bundle)

    assert result["hits"]
    assert result["hits"][0]["id"] == "us1"  # BM25 wins the fused + fallback ranking
    assert result["diagnostics"]["dense_candidates"] == 2
    assert result["diagnostics"]["rerank_mode"] == "lexical-fallback"
    assert set(result["hits"][0]["scores"]) == {"dense", "bm25", "rrf"}
