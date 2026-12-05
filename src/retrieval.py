"""Hybrid retrieval: dense vector search + BM25, fused with RRF, then re-ranked.

Design notes
------------
* **Dense (FAISS ``IndexFlatL2`` + sentence-transformers)** captures paraphrase
  and semantic similarity ("strongest quake" -> "M 7.4").
* **BM25 (pure Python, no extra dependency)** captures the exact tokens that
  matter for this corpus: event ids, place names, magnitude strings.
* **Reciprocal Rank Fusion** combines both rankings without needing to
  normalise incomparable score scales (cosine/L2 vs BM25).
* **Cross-encoder re-ranking** (``ms-marco-MiniLM-L-6-v2``) rescues the cases
  where the bi-encoder is fooled by similarly worded events. If the model
  cannot be loaded (offline / CI), we fall back to a deterministic lexical
  re-ranker so the pipeline never hard-fails.

Everything is cached in-process and reloaded only when index files change.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from collections import Counter
from typing import Any, Iterable

import faiss
import numpy as np

from . import config
from .index_lock import serialize_index_access

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")

_STOPWORDS = {
    "a", "about", "above", "after", "again", "all", "also", "am", "an", "and", "any", "are", "as",
    "at", "be", "been", "before", "being", "below", "between", "both", "but", "by", "can", "did",
    "do", "does", "during", "each", "few", "for", "from", "further", "had", "has", "have", "having",
    "he", "her", "here", "hers", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its",
    "just", "me", "more", "most", "my", "no", "nor", "not", "now", "of", "off", "on", "once", "only",
    "or", "other", "our", "out", "over", "own", "same", "she", "should", "so", "some", "such",
    "than", "that", "the", "their", "them", "then", "there", "these", "they", "this", "those",
    "through", "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you", "your",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall((text or "").lower()) if t not in _STOPWORDS and len(t) > 1]


# --- BM25 --------------------------------------------------------------------
class BM25Index:
    """Okapi BM25 over the document corpus, persisted as JSON."""

    def __init__(self, term_freqs: list[dict[str, int]], doc_len: list[int], k1: float = 1.5, b: float = 0.75):
        self.term_freqs = term_freqs
        self.doc_len = doc_len
        self.k1 = k1
        self.b = b
        self.n_docs = len(term_freqs)
        self.avgdl = (sum(doc_len) / self.n_docs) if self.n_docs else 0.0
        df: Counter[str] = Counter()
        for tf in term_freqs:
            df.update(tf.keys())
        self.idf = {
            term: math.log(1 + (self.n_docs - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    @classmethod
    def build(cls, texts: Iterable[str], k1: float = 1.5, b: float = 0.75) -> "BM25Index":
        term_freqs: list[dict[str, int]] = []
        doc_len: list[int] = []
        for text in texts:
            tokens = tokenize(text)
            term_freqs.append(dict(Counter(tokens)))
            doc_len.append(len(tokens))
        return cls(term_freqs, doc_len, k1=k1, b=b)

    def scores(self, query: str) -> np.ndarray:
        result = np.zeros(self.n_docs, dtype=np.float32)
        query_terms = tokenize(query)
        if not query_terms or not self.n_docs:
            return result
        for term in query_terms:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for idx, tf in enumerate(self.term_freqs):
                freq = tf.get(term)
                if not freq:
                    continue
                norm = freq + self.k1 * (1 - self.b + self.b * (self.doc_len[idx] / (self.avgdl or 1.0)))
                result[idx] += idf * (freq * (self.k1 + 1)) / norm
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "k1": self.k1,
            "b": self.b,
            "term_freqs": self.term_freqs,
            "doc_len": self.doc_len,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "BM25Index":
        return cls(payload["term_freqs"], payload["doc_len"], k1=payload.get("k1", 1.5), b=payload.get("b", 0.75))


# --- Embeddings --------------------------------------------------------------
_embedder = None
_embedder_lock = threading.Lock()


def get_embedder():
    global _embedder
    if _embedder is None:
        with _embedder_lock:
            if _embedder is None:
                try:
                    import torch

                    torch.set_num_threads(max(1, config.TORCH_NUM_THREADS))
                except Exception:
                    pass
                from sentence_transformers import SentenceTransformer

                _embedder = SentenceTransformer(config.EMBED_MODEL_NAME)
    return _embedder


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed with the local MiniLM model; truncated because metadata leads the doc."""
    truncated = [(t or "")[:1200] for t in texts]
    model = get_embedder()
    return np.asarray(
        model.encode(
            truncated,
            batch_size=config.EMBED_BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        ),
        dtype="float32",
    )


# --- Index build/load --------------------------------------------------------
class RetrievalBundle:
    def __init__(self, index, docs: list[dict[str, Any]], bm25: BM25Index, manifest: dict[str, Any]):
        self.index = index
        self.docs = docs
        self.bm25 = bm25
        self.manifest = manifest

    @property
    def doc_count(self) -> int:
        return len(self.docs)


_bundle: RetrievalBundle | None = None
_bundle_stamp: tuple = ()
_bundle_lock = threading.RLock()


def _index_stamp() -> tuple:
    stamps = []
    for path in (config.FAISS_INDEX_PATH, config.BM25_INDEX_PATH, config.DOCS_PATH):
        stamps.append(os.path.getmtime(path) if os.path.exists(path) else 0.0)
    return tuple(stamps)


@serialize_index_access
def build_index(docs: list[dict[str, Any]], provenance: dict[str, Any] | None = None) -> str:
    """Build the FAISS + BM25 indexes and write a manifest."""
    if not docs:
        raise ValueError("No documents available to build the retrieval index")
    os.makedirs(config.INDEX_DIR, exist_ok=True)
    started = time.time()

    texts = [d.get("search_text") or d.get("text", "") for d in docs]
    embeddings = embed_texts(texts)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    _write_faiss(index)

    bm25 = BM25Index.build(texts)
    _write_bm25(bm25)

    from .kml_feed import save_docs_jsonl

    save_docs_jsonl(docs)

    manifest = {
        "built_at": int(time.time()),
        "build_seconds": round(time.time() - started, 2),
        "build_type": "full",
        "doc_count": len(docs),
        "embed_model": config.EMBED_MODEL_NAME,
        "bm25": {"k1": bm25.k1, "b": bm25.b, "avgdl": round(bm25.avgdl, 2)},
        "provenance": provenance or {},
    }
    _write_manifest(manifest)

    global _bundle, _bundle_stamp
    with _bundle_lock:
        _bundle = RetrievalBundle(index, docs, bm25, manifest)
        _bundle_stamp = _index_stamp()
    return config.INDEX_DIR


def _write_manifest(manifest: dict[str, Any]) -> None:
    tmp_path = f"{config.MANIFEST_PATH}.{os.getpid()}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    os.replace(tmp_path, config.MANIFEST_PATH)


def _write_faiss(index) -> None:
    """FAISS writes in place; swap it atomically so readers never see a partial file."""
    tmp_path = f"{config.FAISS_INDEX_PATH}.{os.getpid()}.tmp"
    faiss.write_index(index, tmp_path)
    os.replace(tmp_path, config.FAISS_INDEX_PATH)


def _write_bm25(bm25: "BM25Index") -> None:
    tmp_path = f"{config.BM25_INDEX_PATH}.{os.getpid()}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(bm25.to_dict(), handle)
    os.replace(tmp_path, config.BM25_INDEX_PATH)


@serialize_index_access
def append_to_index(
    new_docs: list[dict[str, Any]],
    existing: RetrievalBundle | None = None,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Incrementally add newly published events without re-embedding the corpus."""
    if not new_docs:
        return {"added": 0}
    bundle = existing or load_index()
    started = time.time()

    texts = [d.get("search_text") or d.get("text", "") for d in new_docs]
    embeddings = embed_texts(texts)
    bundle.index.add(embeddings)
    bundle.docs.extend(new_docs)

    bm25 = BM25Index.build([d.get("search_text") or d.get("text", "") for d in bundle.docs])

    from .kml_feed import save_docs_jsonl

    _write_bm25(bm25)
    save_docs_jsonl(bundle.docs)
    _write_faiss(bundle.index)

    manifest = dict(bundle.manifest or {})
    manifest.update(
        {
            "built_at": int(time.time()),
            "build_seconds": round(time.time() - started, 2),
            "build_type": "incremental",
            "doc_count": len(bundle.docs),
            "embed_model": config.EMBED_MODEL_NAME,
            "provenance": provenance or manifest.get("provenance", {}),
        }
    )
    _write_manifest(manifest)
    bundle.bm25 = bm25
    bundle.manifest = manifest

    global _bundle, _bundle_stamp
    with _bundle_lock:
        _bundle = bundle
        _bundle_stamp = _index_stamp()
    return {"added": len(new_docs), "doc_count": len(bundle.docs), "seconds": manifest["build_seconds"]}


@serialize_index_access
def load_index() -> RetrievalBundle:
    """Load (and cache) the retrieval bundle, rebuilding if missing."""
    global _bundle, _bundle_stamp
    stamp = _index_stamp()
    if _bundle is not None and stamp == _bundle_stamp:
        return _bundle

    with _bundle_lock:
        if _bundle is not None and stamp == _bundle_stamp:
            return _bundle
        if not (os.path.exists(config.FAISS_INDEX_PATH) and os.path.exists(config.BM25_INDEX_PATH)):
            docs = _bootstrap_docs()
            build_index(docs, provenance={"source": "bootstrap"})
            return _bundle  # type: ignore[return-value]

        index = faiss.read_index(config.FAISS_INDEX_PATH)
        with open(config.BM25_INDEX_PATH, "r", encoding="utf-8") as handle:
            bm25 = BM25Index.from_dict(json.load(handle))
        docs = _read_docs()
        manifest: dict[str, Any] = {}
        if os.path.exists(config.MANIFEST_PATH):
            with open(config.MANIFEST_PATH, "r", encoding="utf-8") as handle:
                manifest = json.load(handle)
        if not docs:
            raise FileNotFoundError("Retrieval index is missing documents; rebuild the index")
        if index.ntotal != len(docs):
            # Document rows and vectors must stay aligned; repair instead of returning
            # mismatched citations.
            build_index(docs, provenance={"source": "repair", "reason": "doc/vector mismatch"})
            return _bundle  # type: ignore[return-value]
        _bundle = RetrievalBundle(index, docs, bm25, manifest)
        _bundle_stamp = _index_stamp()
        return _bundle


@serialize_index_access
def index_matches_document_count(doc_count: int) -> bool:
    """Check that the persisted dense and BM25 indexes match the document corpus."""
    if not (os.path.exists(config.FAISS_INDEX_PATH) and os.path.exists(config.BM25_INDEX_PATH)):
        return False
    index = faiss.read_index(config.FAISS_INDEX_PATH)
    if index.ntotal != doc_count:
        return False
    with open(config.BM25_INDEX_PATH, "r", encoding="utf-8") as handle:
        bm25_data = json.load(handle)
    return len(bm25_data["term_freqs"]) == doc_count and len(bm25_data["doc_len"]) == doc_count


def _read_docs() -> list[dict[str, Any]]:
    from .kml_feed import load_docs_jsonl

    return load_docs_jsonl()


def _bootstrap_docs() -> list[dict[str, Any]]:
    """Build documents from the KML feed when no index exists yet."""
    from .kml_feed import build_documents

    docs, _ = build_documents()
    return docs


# --- Search ------------------------------------------------------------------
def semantic_search(bundle: RetrievalBundle, query: str, limit: int) -> list[tuple[int, float]]:
    query_vec = embed_texts([query])
    scores, indices = bundle.index.search(query_vec, min(limit, bundle.doc_count))
    return [(int(i), float(s)) for i, s in zip(indices[0], scores[0]) if 0 <= int(i) < bundle.doc_count]


def bm25_search(bundle: RetrievalBundle, query: str, limit: int) -> list[tuple[int, float]]:
    scores = bundle.bm25.scores(query)
    if not len(scores):
        return []
    top = np.argsort(-scores)[: min(limit, bundle.doc_count)]
    return [(int(i), float(scores[i])) for i in top if scores[i] > 0]


def reciprocal_rank_fusion(
    rankings: list[list[tuple[int, float]]], k: int | None = None
) -> list[tuple[int, float]]:
    """RRF: score = sum(1 / (k + rank)); robust to incomparable score scales."""
    k = k or config.RRF_K
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, (idx, _score) in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda item: -item[1])


# --- Re-ranking --------------------------------------------------------------
_reranker = None
_reranker_failed = False
_reranker_lock = threading.Lock()


def get_reranker():
    global _reranker, _reranker_failed
    if _reranker is None and not _reranker_failed:
        with _reranker_lock:
            if _reranker is None and not _reranker_failed:
                try:
                    from sentence_transformers import CrossEncoder

                    _reranker = CrossEncoder(config.RERANK_MODEL_NAME)
                except Exception:
                    _reranker_failed = True
    return _reranker


def _lexical_rerank_score(query: str, doc: dict[str, Any]) -> float:
    """Deterministic fallback when the cross-encoder model is unavailable."""
    query_terms = tokenize(query)
    if not query_terms:
        return 0.0
    doc_terms = set(tokenize(doc.get("search_text") or doc.get("text", "")))
    hits = sum(1 for term in query_terms if term in doc_terms)
    coverage = hits / len(query_terms)
    numbers = [t for t in query_terms if re.fullmatch(r"\d+(?:\.\d+)?", t)]
    numeric_bonus = 0.0
    meta = doc.get("meta") or {}
    if numbers and isinstance(meta.get("mag"), (int, float)):
        numeric_bonus = 0.15 if f"{meta['mag']:g}" in numbers else 0.0
    return coverage + numeric_bonus


def rerank(
    query: str,
    docs: list[dict[str, Any]],
    top_n: int,
    enabled: bool | None = None,
) -> tuple[list[int], str]:
    """Return ``(order_of_positions, mode)`` after cross-encoder or lexical re-rank."""
    enabled = config.RERANK_ENABLED if enabled is None else enabled
    if not docs:
        return [], "off"
    if not enabled:
        return list(range(len(docs))), "off"

    model = get_reranker()
    if model is not None:
        try:
            pairs = [(query, (d.get("text") or "")[:900]) for d in docs]
            logits = np.asarray(model.predict(pairs), dtype="float32")
            # Blend with lexical coverage: ms-marco is trained on web passages and
            # will demote an exact place/id match that the query names verbatim.
            probabilities = 1.0 / (1.0 + np.exp(-logits))
            lexical = np.asarray([_lexical_rerank_score(query, d) for d in docs], dtype="float32")
            combined = 0.75 * probabilities + 0.25 * np.clip(lexical, 0.0, 1.0)
            order = np.argsort(-combined)[:top_n]
            return [int(i) for i in order], "cross-encoder"
        except Exception:
            pass
    scored = sorted(
        range(len(docs)),
        key=lambda i: _lexical_rerank_score(query, docs[i]),
        reverse=True,
    )
    return scored[:top_n], "lexical-fallback"


# --- Structured intent -------------------------------------------------------
_MAG_DESC_RE = re.compile(r"\b(strongest|largest|biggest|most powerful|greatest|highest magnitude)\b", re.I)
_MAG_ASC_RE = re.compile(r"\b(smallest|weakest|lowest magnitude)\b", re.I)
_DEPTH_DESC_RE = re.compile(r"\b(deepest|deepest quake)\b", re.I)
_DEPTH_ASC_RE = re.compile(r"\b(shallowest|least deep)\b", re.I)

# Words that describe the query shape rather than the event being looked for.
_QUERY_FILLER = {
    "earthquake", "earthquakes", "quake", "quakes", "seismic", "event", "events", "record",
    "records", "data", "usgs", "kml", "past", "month", "monthly", "last", "latest", "recent",
    "strongest", "largest", "biggest", "highest", "greatest", "powerful", "most", "deepest",
    "shallowest", "smallest", "weakest", "lowest", "magnitude", "depth", "deep", "shallow",
    "show", "list", "find", "give", "tell", "which", "what", "where", "occurred", "happened",
    "there", "any", "all", "top", "about", "inside", "within",
}


def structured_intent(query: str) -> tuple[str, bool] | None:
    """Detect superlative questions that need a numeric scan, not similarity."""
    if _MAG_DESC_RE.search(query):
        return "mag", True
    if _MAG_ASC_RE.search(query):
        return "mag", False
    if _DEPTH_DESC_RE.search(query):
        return "depth_km", True
    if _DEPTH_ASC_RE.search(query):
        return "depth_km", False
    return None


def _structured_candidates(bundle: RetrievalBundle, query: str, limit: int) -> tuple[list[int], str | None]:
    """Answer "strongest/deepest ... in <place>" with a metadata scan.

    Embeddings cannot represent "maximum"; scanning structured metadata can, and
    it is O(n) over 10k rows, so it is cheap enough to run per query.
    """
    intent = structured_intent(query)
    if intent is None:
        return [], None
    field, descending = intent
    place_terms = [t for t in tokenize(query) if t not in _QUERY_FILLER]

    def collect(require_place: bool) -> list[tuple[float, int]]:
        rows: list[tuple[float, int]] = []
        for index, doc in enumerate(bundle.docs):
            meta = doc.get("meta") or {}
            value = meta.get(field)
            if not isinstance(value, (int, float)):
                continue
            if require_place and place_terms:
                haystack = f"{meta.get('place', '')} {meta.get('region', '')} {meta.get('title', '')}".lower()
                if not all(term in haystack for term in place_terms):
                    continue
            rows.append((float(value), index))
        return rows

    rows = collect(require_place=True) if place_terms else collect(require_place=False)
    if not rows and place_terms:
        rows = collect(require_place=False)
    rows.sort(key=lambda row: row[0], reverse=descending)
    label = f"{field}_{'desc' if descending else 'asc'}"
    return [index for _value, index in rows[:limit]], label


# --- Public hybrid search ----------------------------------------------------
def hybrid_search(
    query: str,
    k: int | None = None,
    candidates: int | None = None,
    rerank_enabled: bool | None = None,
    bundle: RetrievalBundle | None = None,
) -> dict[str, Any]:
    """Retrieve with dense + BM25, fuse with RRF, then re-rank the shortlist."""
    k = k or config.RETRIEVAL_K
    candidates = candidates or config.RETRIEVAL_CANDIDATES
    started = time.time()

    bundle = bundle or load_index()
    dense = semantic_search(bundle, query, candidates)
    lexical = bm25_search(bundle, query, candidates)
    fused = reciprocal_rank_fusion([dense, lexical])[:candidates]
    structured, intent_label = _structured_candidates(bundle, query, candidates)

    if structured:
        # Superlatives are a numeric question: the metadata scan is authoritative,
        # so do not let a similarity model reorder "strongest" back to "nearest".
        shortlist_indices = structured[: max(k, 1)]
        order, mode = list(range(len(shortlist_indices))), "structured-scan"
    else:
        intent_label = None
        shortlist_indices = []
        for idx in [i for i, _ in fused[: config.RERANK_CANDIDATES]]:
            if idx not in shortlist_indices:
                shortlist_indices.append(idx)
        shortlist_docs = [bundle.docs[idx] for idx in shortlist_indices]
        order, mode = rerank(query, shortlist_docs, top_n=k, enabled=rerank_enabled)

    dense_rank = {idx: rank for rank, (idx, _s) in enumerate(dense, start=1)}
    lexical_rank = {idx: rank for rank, (idx, _s) in enumerate(lexical, start=1)}
    fused_score = {idx: score for idx, score in fused}
    dense_score = {idx: s for idx, s in dense}
    lexical_score = {idx: s for idx, s in lexical}

    hits: list[dict[str, Any]] = []
    for position in order:
        if position >= len(shortlist_indices):
            continue
        idx = shortlist_indices[position]
        doc = bundle.docs[idx]
        hits.append(
            {
                "id": doc["id"],
                "text": doc["text"],
                "meta": doc.get("meta", {}),
                "scores": {
                    "dense": round(dense_score.get(idx, 0.0), 4),
                    "bm25": round(lexical_score.get(idx, 0.0), 4),
                    "rrf": round(fused_score.get(idx, 0.0), 6),
                },
                "ranks": {
                    "dense": dense_rank.get(idx),
                    "bm25": lexical_rank.get(idx),
                },
            }
        )

    return {
        "hits": hits,
        "diagnostics": {
            "query": query,
            "dense_candidates": len(dense),
            "bm25_candidates": len(lexical),
            "fused_candidates": len(fused),
            "returned": len(hits),
            "rerank_mode": mode,
            "structured_intent": intent_label,
            "retrieval_ms": round((time.time() - started) * 1000, 1),
            "doc_count": bundle.doc_count,
        },
    }


if __name__ == "__main__":
    bundle = load_index()
    print(f"Loaded {bundle.doc_count} documents")
    example = hybrid_search("strongest earthquake in Alaska")
    print(json.dumps(example["diagnostics"], indent=2))
    for hit in example["hits"][:3]:
        print(hit["id"], hit["meta"].get("mag"), hit["meta"].get("place"))
