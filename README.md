# Seismic Reporter — Enterprise RAG with Evaluation & Failure Analysis

[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://seismic-reporter.streamlit.app/)
[![CI](https://github.com/Anamijames/Seismic-Reporter-Agentic-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/Anamijames/Seismic-Reporter-Agentic-AI/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

> **Live demo:** [seismic-reporter.streamlit.app](https://seismic-reporter.streamlit.app/)

A retrieval-augmented generation system that answers questions about the last month of global
seismic activity, grounded in the **live USGS KML feed** (`all_month_age.kml`, ~10,000 events).
It is not a "chat with a PDF" demo: it implements a hybrid retriever, a cross-encoder re-ranker,
input/output guardrails, and a deterministic 60-question evaluation suite with documented failures.

---

## 1. Architecture

```mermaid
flowchart LR
    subgraph Feed["Realtime data"]
        USGS["USGS KML feed<br/>all_month_age.kml<br/>(refresh 15 min)"]
        PARSER["kml_feed.py<br/>namespace-aware KML parser<br/>+ description HTML extractor"]
        DOCS[("Normalised documents<br/>data/usgs_docs.jsonl")]
        USGS -->|"live fetch, cache fallback"| PARSER --> DOCS
    end

    subgraph Index["Hybrid index (data/index)"]
        EMB["MiniLM-L6-v2<br/>dense embeddings"]
        FAISS[("FAISS IndexFlatL2")]
        BM25[("Okapi BM25<br/>inverted index")]
        MANIFEST["manifest.json<br/>feed timestamp + build metrics"]
        DOCS --> EMB --> FAISS
        DOCS --> BM25
        DOCS --> MANIFEST
    end

    subgraph Query["Query path"]
        Q["User question"] --> G1{"Input guard<br/>injection / toxic /<br/>out-of-scope"}
        G1 -->|block| REFUSE["Refusal + guidance"]
        G1 -->|allow| HYB["Hybrid retrieval"]
        FAISS --> HYB
        BM25 --> HYB
        HYB --> RRF["Reciprocal Rank Fusion"]
        RRF --> CE["Cross-encoder re-rank<br/>ms-marco-MiniLM-L-6"]
        CE --> STATS["Analytics block<br/>counts / extremes / regions"]
        STATS --> ROUTE{"Count or ranking<br/>question?"}
        ROUTE -->|yes| COMPUTED["Deterministic answer<br/>from metadata"]
        ROUTE -->|no| PROMPT["Grounded prompt"]
        COMPUTED --> ANSWER["Answer + cited events"]
        PROMPT --> GROQ["Groq Chat Completions<br/>gpt-oss-20b"]
        GROQ --> G2{"Output guard<br/>number + context grounding"}
        G2 -->|unsupported| WITHHOLD["Withhold answer<br/>show sources"]
        G2 -->|grounded| ANSWER["Answer + cited events"]
    end
```

### Index artefacts (what lands in `data/index/`)

```mermaid
erDiagram
    MANIFEST ||--|| FAISS_INDEX : describes
    MANIFEST ||--|| BM25_INDEX : describes
    MANIFEST ||--|| DOCUMENTS : describes
    MANIFEST {
        int built_at
        float build_seconds
        int doc_count
        string embed_model
        string provenance_source
        string feed_updated
    }
    DOCUMENTS {
        string id PK
        string text
        string search_text
        json meta
    }
    DOCUMENTS ||--|| FAISS_INDEX : "row n ↔ vector n"
    DOCUMENTS ||--|| BM25_INDEX : "row n ↔ term freqs n"
    DOCUMENTS {
        float meta_mag
        float meta_depth_km
        string meta_time_utc
        string meta_region
        string meta_alert
        int meta_tsunami
        int meta_felt_reports
    }
```

### Request lifecycle

```mermaid
sequenceDiagram
    participant U as User
    participant UI as Streamlit UI
    participant RAG as src/rag.py
    participant RET as Hybrid retriever
    participant GR as src/guardrails.py
    participant LLM as Groq

    U->>UI: "How many quakes were M5+ this month?"
    UI->>RAG: query_rag(question, k, rerank, guardrails)
    RAG->>GR: check_input()
    GR-->>RAG: allowed (in-scope)
    RAG->>RET: dense top-30 + BM25 top-30
    RET->>RET: RRF fusion → cross-encoder top-k
    RET-->>RAG: hits + scores + rerank mode
    RAG->>RAG: analytics.build_context() → dataset stats
    RAG->>LLM: grounded prompt (evidence + stats)
    LLM-->>RAG: draft answer
    RAG->>GR: check_output(answer, context)
    GR-->>RAG: grounded → return / unsupported → withhold
    RAG-->>UI: answer, sources, diagnostics
```

---

## 2. What the system actually does

1. **Realtime ingestion** — `src/kml_feed.py` downloads the same KML endpoint the bundled
   `all_month_age.kml` was generated from (`KML_SOURCE_URL`), caches it for offline runs and
   falls back to the local file. Every event is normalised into a readable document plus a
   structured `meta` block: event type, magnitude, place, region, UTC time (and epoch), depth,
   coordinates, PAGER alert, ShakeMap MMI, DYFI report count and tsunami flag.
2. **Hybrid retrieval** — FAISS dense vectors (MiniLM-L6-v2) + Okapi BM25 over the same documents,
   combined with Reciprocal Rank Fusion.
3. **Cross-encoder re-ranking** — `cross-encoder/ms-marco-MiniLM-L-6-v2` re-scores the fused
   shortlist. If the model cannot be loaded the pipeline falls back to a deterministic lexical
   re-ranker instead of failing.
4. **Guardrails** — prompt-injection, toxic, oversized and out-of-scope inputs are blocked before
   any LLM call; generated answers are checked for hallucinated numbers and insufficient context
   support before being shown.
5. **Grounded generation** — Groq `openai/gpt-oss-20b` (with a fallback chain), temperature 0.1,
   short prompt, event-id citations required. Counting and ranking questions never reach the model.
6. **Evaluation** — 60 deterministic question/context pairs, scored on faithfulness, answer
   relevance and context recall, with a failure report checked into `data/eval/`.

### Realtime behaviour without burning CPU

The USGS feed updates roughly every minute, but re-embedding ~10,000 documents every
minute is wasteful. `refresh_index()` therefore:

1. reads the feed's `Updated ... UTC` stamp and does **nothing** if it is unchanged;
2. embeds and appends **only newly published events** (`append_to_index`), rebuilding BM25
   (seconds) while leaving FAISS vectors untouched;
3. falls back to a full rebuild only when events roll out of the 30-day window or when more
   than `INCREMENTAL_MAX_CHURN` of the corpus changed at once.

The feed timestamps and build type (`full` / `incremental`) are recorded in
`data/index/manifest.json` and shown in the UI sidebar.

All index writes are atomic (`tmp` file + `os.replace`), so a background refresh can never
serve a half-written corpus, and `load_index()` refuses to pair document rows with a vector
count that does not match.

### Why the old extraction looked wrong

The previous pipeline hit the GeoJSON API and wrote `time: 1785386966450`, `felt: None` and raw
`[lon, lat, depth]` arrays into the document text. Embeddings of epoch milliseconds and `None`
strings carry no meaning, so retrieval matched noise and answers were vague. The KML parser writes
`Time: 2026-11-30 03:07:41 UTC`, `Depth: 10.0 km`, `PAGER alert level: green` and a resolved
`Region:` field, and adds a `search_text` field with magnitude and hazard synonyms for BM25.

---

## 3. Design decisions and the "why"

| Decision | Choice | Why |
|---|---|---|
| Vector store | **FAISS local index** | ~10k vectors need no managed server, but a full CPU rebuild takes many minutes on this machine; incremental refresh avoids repeating that cost. pgvector/Qdrant become worthwhile when concurrent writers, multi-tenant filtering, or horizontal scaling are required. |
| Keyword search | **Okapi BM25 implemented in ~60 lines** | Event ids (`us6000uee5`), station names and magnitude strings are exact-match signals BM25 nails and embeddings blur. `rank_bm25` would add a dependency for the same maths; the local implementation is testable and deterministic. |
| Fusion | **Reciprocal Rank Fusion** | Dense L2 distances and BM25 scores are not comparable. RRF only needs ranks, needs no per-query score calibration, and is robust when one retriever returns nothing. |
| Re-ranker | **Cross-encoder ms-marco-MiniLM-L-6** | Biggest single quality win per dollar: ~24 candidates, ~40 ms CPU, no API cost. Cohere Rerank is a drop-in upgrade when latency budget and a paid key exist (`RERANK_MODEL_NAME`). |
| Guardrails | **Deterministic local rules + corpus-centroid scope check** | NeMo Guardrails/Llama Guard require an extra model call per request (latency, cost, hosted dependency) and produce non-reproducible evaluations. The rules here are inspectable, unit-tested and reproducible; the README states plainly they are not a trained classifier. |
| Generation | **Groq `openai/gpt-oss-20b`, temperature 0.1** | The configured model is served through Groq's OpenAI-compatible API, with a fallback chain. The system prompt requires evidence-only answers and event-id citations, which the output guard checks. |
| Numeric & ranking questions | **Computed in `src/analytics.py`, not generated** | Asked "how many M5+ events", the LLM answered "5" while the corpus held 170 — a confident hallucination no similarity score would catch. Counts, extremes, per-region totals and tsunami flags are now computed from structured metadata (`answer_path: analytics:*`), so the number cannot be invented. The LLM only writes prose when no deterministic answer exists. |
| Budget | **$0/month** | FAISS on disk, local embeddings, Groq free tier, Streamlit Community Cloud free tier. No pgvector host, no Cohere subscription, no guardrail API. |

---

## 4. Evaluation

```bash
# regenerate the deterministic ground truth from the current corpus
python -m src.evaluate --build-qa --limit 60

# run the suite with the real LLM (costs Groq tokens)
python -m src.evaluate --limit 60 --generator groq

# offline/CI smoke run, no LLM calls
python -m src.evaluate --limit 10 --generator extractive

# opt-in Ragas judge (uses Groq tokens in addition to the deterministic metrics)
pip install -r requirements-eval.txt
python -m src.evaluate --limit 10 --generator groq --ragas
```

Metrics are computed by `src/evaluate.py` and written to `data/eval/report.json` +
`data/eval/report.md`:

- **Faithfulness** — every answer sentence must be supported by the retrieved context; any number
  that does not appear in the context counts as unsupported.
- **Answer relevance** — embedding cosine similarity between question and answer.
- **Context recall** — fraction of ground-truth event ids and evidence facts present in the
  retrieved context.

The default evaluator is deterministic and offline. The optional `--ragas` run adds independent
LLM-judge faithfulness, answer-relevance and context-recall scores; it requires `requirements-eval.txt`
and uses Groq tokens. Errors (rate limits) and guard refusals are reported separately and excluded from the metric means:
scoring canned fallback text as "faithful" would flatter the system. `--pause` throttles the suite to
stay inside the free tier.

### Results — 60 questions, live corpus, `--generator groq`

> Snapshot from the checked-in report generated 2026-12-05 UTC; rerun after pipeline or corpus
> changes before presenting these scores as current.

| Metric | Score |
|---|---|
| Faithfulness | **1.000** |
| Answer relevance | **0.750** |
| Context recall | **0.975** |

- 60 questions, **60 answered, 0 errors, 0 blocked**, 1 low-recall failure (see below).
- Mean latency 5.0 s, p95 10.2 s per question on a 4-core CPU box (retrieval + cross-encoder + Groq).
- **16 answers were computed deterministically** (11 tsunami checks + 5 aggregates/rankings) and 44 were generated by the LLM — `answer_path` in each report row shows which.

| Question type | n | Faithfulness | Answer relevance | Context recall |
|---|---|---|---|---|
| magnitude_lookup | 11 | 1.00 | 0.757 | 1.00 |
| time_lookup | 11 | 1.00 | 0.710 | 1.00 |
| depth_lookup | 11 | 1.00 | 0.758 | 1.00 |
| tsunami_check | 11 | 1.00 | 0.793 | 1.00 |
| pager_alert | 11 | 1.00 | 0.736 | 1.00 |
| aggregate (count/strongest/deepest/region/shallow) | 5 | 1.00 | 0.736 | 0.70 |

Faithfulness is a **gated** metric: the output guard withholds any answer whose numbers or claims are not
in the retrieved context, so the 1.000 means "of the answers the system was willing to return, every
sentence and number is traceable to the context" — not that the generator never errs. The failure log and
`data/runtime/query_log.jsonl` keep the withheld drafts for inspection.

Full artefacts: `data/eval/qa_pairs.jsonl` (the 60 pairs) and `data/eval/report.md` / `report.json`.

### Failure analysis

See [section 6](#6-failure-analysis).

---

## 5. Quick start

```bash
python -m venv venv
# Windows: .\venv\Scripts\activate    macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # set GROQ_API_KEY
python -m src.ingest          # parse the KML feed into data/usgs_docs.jsonl
python -c "from src.rag import refresh_index; print(refresh_index())"   # build FAISS + BM25
streamlit run app/streamlit_app.py
```

If you already created the environment, rerun `pip install -r requirements.txt` to install
`tf-keras`, which Transformers needs when Keras 3 is present.

Open http://localhost:8501. The app refreshes the feed automatically on a
`INDEX_REFRESH_MINUTES` schedule and offers a manual "Refresh live feed + rebuild index" button.

The built index ships in `data/index/` (~35 MB) so a hosted demo boots instantly instead of
re-embedding 10k events on first page load. Delete that directory and call `refresh_index()` to
rebuild it from scratch. This machine benchmarks at ~13 docs/s of embedding with 4 torch threads
(2 threads was 4x slower) — that is why `TORCH_NUM_THREADS` exists and why refresh is incremental.

### Run tests

```bash
pytest -q
```

### Docker

```bash
docker compose up --build   # Streamlit :8501, MLflow :5000
```

---

## 6. Failure analysis

The suite is built to expose failures, not to flatter the system. These are the modes found while
building and benchmarking it — including one bug the evaluation itself caught:

| Failure mode | Example | Root cause | Mitigation |
|---|---|---|---|
| **LLM cannot count** (measured) | Asked "how many M5+ events?", the model answered **"5"** and listed 5 retrieved events while the corpus held **170**. It also invented a list of duplicated events for the same question | No retrieved chunk contains a corpus-wide count, and a generator has no way to see the other 10,000 rows; the output guard passed it because "5" exists in the context as `M5.0` | Counting/ranking questions are now **computed** in `src/analytics.py` (`answer_path: analytics:*`), so the number is metadata-derived; this fixed 16 of 60 benchmark questions outright |
| **Co-located events** | "295 km ESE of Attu Station" matches ~10 distinct events; the model cited `us6000ueee` when asked about `us6000uee5` | USGS place strings repeat across mainshock/aftershock clusters, so similarity alone cannot disambiguate an id | Event ids are first-class BM25 tokens; superlative questions use the metadata scan; the benchmark now names the event id, which is what a production support tool would do |
| **Guard false positive on dates** (found by the eval) | A correct answer was withheld for "unsupported numbers 11 and 30" | The number regex captured the hyphens in `2026-11-30` as negative signs, so `30` never matched `-30` | Regex fixed to `\d+(\.\d+)?`; guard and metric code share the same behaviour. This is the clearest example of the suite paying for itself |
| **Free-tier rate limits** | 30 of 60 answers failed with Groq `429` in an earlier run | 60 sequential calls in ~2 minutes plus a duplicated evaluator process | Retry with back-off per model, `--pause` throttling, and error/blocked questions excluded from metric means (they are canned text) |
| **Benchmark drift** | The one remaining low-recall failure (`qa-005`, shallow-count) | QA pairs are generated from a live corpus; 3 new events arrived during the 6-minute run, shifting a count by 0.03% | Documented rather than hidden: freeze the feed (`KML_SOURCE_MODE=local`) or generate pairs and evaluate in the same snapshot |
| **Missing magnitude** | ~600 of 10,088 events have no magnitude | USGS publishes some events (`type: quarry blast`, low-quality automatic solutions) without `mag` | Documents state `Magnitude: unknown`; analytics separates `with_magnitude` from total; questions about those events are answered with the available fields |
| **Depth vs coordinates mix-up** | Early answers confused depth with the third KML coordinate (always `0`) | The KML `Point` altitude is 0; real depth lives in the balloon HTML | Depth is parsed from `<dt>Depth</dt>` with the coordinate as fallback |
| **Time formatting** | Epoch milliseconds were unreadable to users and to the embedder | Raw GeoJSON fields were pasted into documents | `time_utc` ISO-like string plus `time_epoch` for sorting/analytics |
| **Unsupported numbers** | Model invented casualties while the corpus has no casualty data | The feed has no damage/fatality fields | Output guard rejects any number absent from context and withholds the answer; the failure is logged to `data/runtime/query_log.jsonl` |
| **Off-topic prompts** | "write me a marketing plan" | Open chat endpoint | Input guard blocks out-of-scope questions via vocabulary + corpus-centroid similarity |
| **Cross-encoder unavailable** | CI without model weights | No network / cold cache | Automatic fallback to lexical re-ranking (`rerank_mode` is reported in diagnostics and the UI) |
| **Cross-encoder demotes exact matches** | "magnitude of earthquake near 295 km ESE of Attu Station" ranked the right event below unrelated ones | ms-marco is trained on web passages and ignores ids/coordinates | Re-rank score blends cross-encoder probability with lexical coverage (0.75 / 0.25) — recall on `magnitude_lookup` went from 0.86 to 1.00 |

Failure telemetry: every query appends retrieval diagnostics, guardrail verdicts, latency and
source ids to `data/runtime/query_log.jsonl`, so a failing question can be replayed against
`src/evaluate.py`.

**Known limitations**
- The corpus is a rolling 30-day window; questions about older events are out of scope by design.
- No damage/fatality data exists in the feed, so the system refuses those questions rather than guessing.
- The guardrail is rules + embedding scope, not a trained classifier, and will miss obfuscated abuse.
- Roughly 6% of events lack magnitude; aggregates state the denominator explicitly.
- Superlative questions are answered from a metadata scan; a question that mixes a superlative with a
  complex filter ("strongest quake in a region touched by a tsunami") falls back to retrieval.
- p95 latency is ~10 s on 4 CPU cores, dominated by the cross-encoder. GPU or Cohere Rerank would cut it.

---

## 7. Project structure

```text
app/streamlit_app.py        Streamlit UI: chat, retrieval diagnostics, freshness, eval panel
src/config.py               All env-driven settings in one place
src/index_lock.py           Cross-process locking for shared index files
src/kml_feed.py             KML fetch/parse/normalise (realtime ingestion)
src/retrieval.py            FAISS + BM25 + RRF + cross-encoder re-ranking
src/guardrails.py           Input/output guardrails
src/analytics.py            Corpus statistics + deterministic count/ranking answers
src/rag.py                  Orchestration, Groq generation, scheduler, query logging
src/evaluate.py             Deterministic eval suite + QA-pair generator
src/ingest.py               Compatibility shim over the KML ingestion
data/kml/all_month_age.kml  Bundled USGS feed (offline fallback + test fixture)
data/index/                 Prebuilt FAISS + BM25 index and manifest (fast first boot)
data/usgs_docs.jsonl        Normalised corpus (regenerated by ingestion)
data/eval/qa_pairs.jsonl    60 question/context pairs
data/eval/report.md         Latest evaluation report
tests/                      Unit tests for parsing, retrieval, guardrails, RAG, metrics
```

---

## 8. Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | – | Groq API key (required for answers) |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Chat model (falls back through `GROQ_FALLBACK_MODELS`) |
| `KML_SOURCE_URL` | USGS all-month KML | Live feed |
| `KML_LOCAL_PATH` | `./data/kml/all_month_age.kml` | Offline fallback |
| `KML_SOURCE_MODE` | `auto` | `auto` / `live` / `local` |
| `EMBED_MODEL_NAME` | `all-MiniLM-L6-v2` | Dense embedding model |
| `TORCH_NUM_THREADS` | `os.cpu_count()` | Embedding threads (torch defaulted to 2 of 4 cores: 4x slower) |
| `RERANK_ENABLED` | `true` | Cross-encoder re-ranking |
| `RERANK_MODEL_NAME` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Re-ranker |
| `RAG_RETRIEVAL_K` | `5` | Chunks returned |
| `RAG_CANDIDATES` | `30` | Candidates per retriever |
| `INDEX_REFRESH_MINUTES` | `15` | Auto-refresh interval |
| `INCREMENTAL_MAX_CHURN` | `0.25` | Share of new events above which a full rebuild runs |
| `FULL_REBUILD_REMOVED_SHARE` | `0.05` | Rebuild once this share of the corpus ages out of the window |
| `GUARDRAILS_ENABLED` | `true` | Master guardrail switch |
| `GUARDRAIL_MIN_ANSWER_COVERAGE` | `0.35` | Output grounding threshold |
| `QUERY_LOG_ENABLED` | `true` | Failure telemetry log |
| `ENABLE_MLFLOW` | `false` | Optional MLflow tracking |
