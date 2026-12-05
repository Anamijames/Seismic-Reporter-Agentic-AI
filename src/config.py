"""Central configuration for the Seismic Reporter RAG pipeline.

Every tunable is read from the environment once here so the rest of the code
base never has to re-parse strings. Tests can monkeypatch module attributes.
"""
from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _path(value: str, default: str) -> str:
    path = value or default
    if not os.path.isabs(path):
        path = os.path.join(PROJECT_ROOT, path)
    return os.path.abspath(path)


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


# --- Storage -----------------------------------------------------------------
DATA_DIR = _path(os.getenv("DATA_DIR", "./data"), "./data")
INDEX_DIR = _path(os.getenv("INDEX_DIR", "./data/index"), "./data/index")
# FAISS_INDEX_PATH is deprecated: the index now always lives in INDEX_DIR so a
# stale value in an old .env cannot split the index across directories.
FAISS_INDEX_PATH = os.path.join(INDEX_DIR, "faiss.index")
BM25_INDEX_PATH = os.path.join(INDEX_DIR, "bm25.json")
MANIFEST_PATH = os.path.join(INDEX_DIR, "manifest.json")
DOCS_PATH = _path(os.getenv("DOCS_PATH", "./data/usgs_docs.jsonl"), "./data/usgs_docs.jsonl")
QUERY_LOG_PATH = _path(os.getenv("QUERY_LOG_PATH", "./data/runtime/query_log.jsonl"), "./data/runtime/query_log.jsonl")
EVAL_DIR = _path(os.getenv("EVAL_DIR", "./data/eval"), "./data/eval")
EVAL_QA_PATH = os.path.join(EVAL_DIR, "qa_pairs.jsonl")
EVAL_REPORT_PATH = os.path.join(EVAL_DIR, "report.json")

# --- KML feed ----------------------------------------------------------------
KML_SOURCE_URL = os.getenv(
    "KML_SOURCE_URL",
    "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_month_age.kml",
)
KML_LOCAL_PATH = _path(
    os.getenv("KML_LOCAL_PATH", "./data/kml/all_month_age.kml"), "./data/kml/all_month_age.kml"
)
KML_CACHE_PATH = _path(os.getenv("KML_CACHE_PATH", "./data/cache/all_month_age.kml"), "./data/cache/all_month_age.kml")
# auto = live feed first, bundled KML as fallback; live = fail if offline; local = file only
KML_SOURCE_MODE = os.getenv("KML_SOURCE_MODE", "auto").strip().lower()
KML_FETCH_TIMEOUT = _int("KML_FETCH_TIMEOUT", 45)
MAX_DOCS = _int("MAX_DOCS", 12000)

# --- Models ------------------------------------------------------------------
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "all-MiniLM-L6-v2")
EMBED_BATCH_SIZE = _int("EMBED_BATCH_SIZE", 64)
# torch defaults to 2 threads on 4-core Windows boxes; use the whole CPU unless told otherwise
TORCH_NUM_THREADS = _int("TORCH_NUM_THREADS", max(1, os.cpu_count() or 1))
RERANK_MODEL_NAME = os.getenv("RERANK_MODEL_NAME", "cross-encoder/ms-marco-MiniLM-L-6-v2")
RERANK_ENABLED = _bool("RERANK_ENABLED", True)
RERANK_CANDIDATES = _int("RERANK_CANDIDATES", 12)

# --- Retrieval ---------------------------------------------------------------
RETRIEVAL_K = _int("RAG_RETRIEVAL_K", 5)
RETRIEVAL_CANDIDATES = _int("RAG_CANDIDATES", 30)
RRF_K = _int("RAG_RRF_K", 60)
INDEX_REFRESH_MINUTES = _int("INDEX_REFRESH_MINUTES", 15)
INDEX_REFRESH_DAYS = _int("INDEX_REFRESH_DAYS", 30)
# Re-embed only new events unless more than this share of the corpus changed
INCREMENTAL_MAX_CHURN = _float("INCREMENTAL_MAX_CHURN", 0.25)
# Never trigger a full rebuild for a handful of events on a small/local corpus
INCREMENTAL_MIN_NEW = _int("INCREMENTAL_MIN_NEW", 100)
# Full rebuild only once this share of the corpus has aged out of the feed window
FULL_REBUILD_REMOVED_SHARE = _float("FULL_REBUILD_REMOVED_SHARE", 0.05)

# --- Generation --------------------------------------------------------------
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
# Tried in order when the primary model is not available to the API key
GROQ_FALLBACK_MODELS = [
    m.strip()
    for m in os.getenv("GROQ_FALLBACK_MODELS", "openai/gpt-oss-120b,llama-3.3-70b-versatile").split(",")
    if m.strip()
]
GROQ_API_BASE = os.getenv("GROQ_API_BASE", "https://api.groq.com/openai/v1")
GROQ_TIMEOUT = _int("GROQ_TIMEOUT", 60)
GROQ_TEMPERATURE = _float("GROQ_TEMPERATURE", 0.1)
RAG_MAX_TOKENS = _int("RAG_MAX_TOKENS", 320)

# --- Guardrails --------------------------------------------------------------
GUARDRAILS_ENABLED = _bool("GUARDRAILS_ENABLED", True)
GUARDRAIL_MAX_INPUT_CHARS = _int("GUARDRAIL_MAX_INPUT_CHARS", 2000)
GUARDRAIL_MIN_ANSWER_COVERAGE = _float("GUARDRAIL_MIN_ANSWER_COVERAGE", 0.35)
GUARDRAIL_MIN_SEMANTIC_SCOPE = _float("GUARDRAIL_MIN_SEMANTIC_SCOPE", 0.22)

# --- Observability -----------------------------------------------------------
MLFLOW_ENABLED = _bool("ENABLE_MLFLOW", False)
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI")
QUERY_LOG_ENABLED = _bool("QUERY_LOG_ENABLED", True)
