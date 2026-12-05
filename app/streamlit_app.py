import json
import os
import sys
import urllib.parse
from datetime import datetime, timezone

import streamlit as st
from dotenv import load_dotenv

# Ensure project root is on sys.path so `src` package imports work when Streamlit changes cwd
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

load_dotenv()

# Streamlit Cloud does not automatically provide a .env file.
if not os.getenv("GROQ_API_KEY"):
    secrets = getattr(st, "secrets", None)
    if secrets is not None and "GROQ_API_KEY" in secrets:
        secret_key = secrets["GROQ_API_KEY"]
        if secret_key:
            os.environ["GROQ_API_KEY"] = str(secret_key).strip()

from src import config  # noqa: E402
from src.rag import (  # noqa: E402
    ensure_index_fresh,
    index_status,
    query_rag,
    refresh_index,
    start_index_refresh_scheduler,
)
from src.kml_feed import load_docs_jsonl  # noqa: E402

st.set_page_config(
    page_title="Seismic Reporter",
    page_icon="🌎",
    layout="wide",
    initial_sidebar_state="collapsed",
)

AUTHOR_NAME = os.getenv("AUTHOR_NAME", "Anami James A")
REPO_URL = os.getenv("REPO_URL", "https://github.com/Anamijames/Seismic-Reporter-Agentic-AI")

start_index_refresh_scheduler(interval_minutes=config.INDEX_REFRESH_MINUTES)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "show_about" not in st.session_state:
    st.session_state.show_about = False

# --- Styling -----------------------------------------------------------------
# Bespoke CSS: the layout is a CSS grid so the hero reflows on its own at any
# width, and the globe is a pure CSS/SVG animation (no JS, no external images),
# which keeps the demo fast and fully offline-capable.
APP_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
    --bg-1: #f2f7ff;
    --bg-2: #e7f7f0;
    --ink: #0f2334;
    --muted: #4a6478;
    --card: rgba(255, 255, 255, 0.82);
    --card-strong: rgba(255, 255, 255, 0.95);
    --border: rgba(15, 35, 52, 0.12);
    --accent: #1f7ae0;
    --accent-2: #12b886;
    --accent-3: #f2a33c;
    --glow: rgba(31, 122, 224, 0.28);
    --footer-bg: rgba(255, 255, 255, 0.72);
    --chat-bg: rgba(255, 255, 255, 0.86);
}

@media (prefers-color-scheme: dark) {
    :root {
        --bg-1: #0a1522;
        --bg-2: #10222f;
        --ink: #e8f1fa;
        --muted: #a8bdd0;
        --card: rgba(11, 23, 37, 0.78);
        --card-strong: rgba(13, 27, 43, 0.92);
        --border: rgba(168, 195, 222, 0.2);
        --accent: #58b0ff;
        --accent-2: #3ddc97;
        --accent-3: #ffc266;
        --glow: rgba(88, 176, 255, 0.32);
        --footer-bg: rgba(7, 15, 25, 0.7);
        --chat-bg: rgba(12, 25, 40, 0.82);
    }
}

[data-theme="dark"] {
    --bg-1: #0a1522;
    --bg-2: #10222f;
    --ink: #e8f1fa;
    --muted: #a8bdd0;
    --card: rgba(11, 23, 37, 0.78);
    --card-strong: rgba(13, 27, 43, 0.92);
    --border: rgba(168, 195, 222, 0.2);
    --accent: #58b0ff;
    --accent-2: #3ddc97;
    --accent-3: #ffc266;
    --glow: rgba(88, 176, 255, 0.32);
    --footer-bg: rgba(7, 15, 25, 0.7);
    --chat-bg: rgba(12, 25, 40, 0.82);
}

html, body, .stApp { color: var(--ink); }

.stApp {
    background:
        radial-gradient(60vw 60vw at 12% -10%, rgba(31, 122, 224, 0.18), transparent 62%),
        radial-gradient(52vw 52vw at 92% 4%, rgba(18, 184, 134, 0.16), transparent 58%),
        radial-gradient(46vw 46vw at 50% 108%, rgba(242, 163, 60, 0.14), transparent 60%),
        linear-gradient(180deg, var(--bg-1), var(--bg-2));
    background-attachment: fixed;
}

/* Drifting aurora blobs: the "flowing" backdrop behind everything. */
.stApp::before {
    content: "";
    position: fixed;
    inset: -20vmax;
    z-index: 0;
    pointer-events: none;
    background:
        radial-gradient(22vmax 22vmax at 30% 40%, rgba(31, 122, 224, 0.20), transparent 70%),
        radial-gradient(20vmax 20vmax at 70% 60%, rgba(18, 184, 134, 0.18), transparent 70%),
        radial-gradient(18vmax 18vmax at 50% 20%, rgba(242, 163, 60, 0.12), transparent 70%);
    filter: blur(6px);
    animation: aurora 26s ease-in-out infinite alternate;
}

section.main > div,
[data-testid="stMainBlockContainer"] {
    max-width: 1080px;
    margin: 0 auto;
    padding-bottom: 84px;
    position: relative;
    z-index: 1;
}

/* --- Hero ---------------------------------------------------------------- */
.hero {
    display: grid;
    grid-template-columns: minmax(0, 1.45fr) minmax(220px, 0.55fr);
    gap: clamp(1rem, 3vw, 2.2rem);
    align-items: center;
    padding: clamp(1.1rem, 2.6vw, 2rem);
    margin: 0.4rem 0 1rem;
    border: 1px solid var(--border);
    border-radius: 22px;
    background: var(--card);
    backdrop-filter: blur(14px) saturate(1.1);
    box-shadow: 0 18px 46px rgba(10, 27, 46, 0.10);
    animation: rise 620ms cubic-bezier(0.22, 1, 0.36, 1);
    overflow: hidden;
}

.eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--muted);
    border: 1px solid var(--border);
    background: var(--card-strong);
    border-radius: 999px;
    padding: 0.3rem 0.7rem;
}

.eyebrow .pulse-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--accent-2);
    box-shadow: 0 0 0 0 rgba(18, 184, 134, 0.55);
    animation: ping 2.1s ease-out infinite;
}

.hero h1 {
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(1.85rem, 4.4vw, 3.15rem);
    line-height: 1.03;
    letter-spacing: -0.035em;
    margin: 0.65rem 0 0.5rem;
}

.hero h1 .grad {
    background: linear-gradient(96deg, var(--accent), var(--accent-2) 45%, var(--accent-3) 80%, var(--accent));
    background-size: 280% auto;
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
    animation: flow-text 9s linear infinite;
}

.hero .lede {
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: clamp(0.94rem, 1.25vw, 1.03rem);
    line-height: 1.62;
    color: var(--muted);
    margin: 0 0 1rem;
    max-width: 62ch;
}

.chips { display: flex; flex-wrap: wrap; gap: 0.5rem; }

.chip {
    display: inline-flex;
    align-items: baseline;
    gap: 0.4rem;
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 0.78rem;
    color: var(--muted);
    border: 1px solid var(--border);
    background: var(--card-strong);
    border-radius: 999px;
    padding: 0.32rem 0.72rem;
    white-space: nowrap;
}

.chip b {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.9rem;
    color: var(--ink);
}

/* --- Rotating globe ------------------------------------------------------ */
.globe-stage {
    position: relative;
    justify-self: center;
    width: min(100%, 300px);
    aspect-ratio: 1 / 1;
    display: grid;
    place-items: center;
}

.globe {
    position: relative;
    width: 100%;
    height: 100%;
    border-radius: 50%;
    overflow: hidden;
    background:
        radial-gradient(circle at 30% 24%, #6fbcff 0%, #2a6fbc 36%, #16425f 70%, #0a1f2f 100%);
    box-shadow:
        inset -14px -10px 34px rgba(0, 0, 0, 0.55),
        inset 10px 8px 24px rgba(255, 255, 255, 0.10),
        0 24px 60px var(--glow);
}

/* The epicenter map is a data-URI SVG painted as a repeating background, so
   it survives Streamlit's HTML sanitising and needs no external image. */
.globe-map {
    position: absolute;
    top: 0;
    left: 0;
    width: 200%;
    height: 100%;
    background-repeat: repeat-x;
    background-size: 50% 100%;
    background-position: 0 0;
    animation: globe-spin 64s linear infinite;
    will-change: transform, opacity;
}

.globe-grid {
    position: absolute;
    inset: 0;
    border-radius: 50%;
    background-image:
        repeating-linear-gradient(90deg, rgba(180, 225, 255, 0.10) 0 1px, transparent 1px 26px),
        repeating-linear-gradient(0deg, rgba(180, 225, 255, 0.10) 0 1px, transparent 1px 26px);
    mix-blend-mode: screen;
    opacity: 0.55;
    animation: grid-drift 42s linear infinite;
}

.globe-shade {
    position: absolute;
    inset: 0;
    border-radius: 50%;
    pointer-events: none;
    background:
        radial-gradient(circle at 30% 24%, rgba(255, 255, 255, 0.34), transparent 40%),
        radial-gradient(circle at 74% 80%, rgba(0, 0, 0, 0.42), transparent 64%);
    box-shadow: inset 0 0 34px rgba(0, 0, 0, 0.45);
}

.globe-orbit {
    position: absolute;
    inset: -9%;
    border-radius: 50%;
    border: 1px dashed rgba(31, 122, 224, 0.42);
    animation: orbit 22s linear infinite;
}

.globe-orbit::after {
    content: "";
    position: absolute;
    top: 50%;
    left: -4px;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--accent);
    box-shadow: 0 0 12px var(--accent);
}

.globe-caption {
    position: absolute;
    bottom: -1.35rem;
    left: 50%;
    transform: translateX(-50%);
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 0.7rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--muted);
    white-space: nowrap;
}

/* --- Panels, chat, footer ------------------------------------------------ */
.panel {
    border: 1px solid var(--border);
    background: var(--card);
    border-radius: 18px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.9rem;
    animation: rise 520ms ease-out;
}

.panel h3 {
    font-family: 'Space Grotesk', sans-serif;
    margin: 0 0 0.6rem;
    font-size: 1.02rem;
}

.small-note {
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 0.9rem;
    color: var(--muted);
}

.mini-stats { display: grid; grid-template-columns: 1fr 1fr; gap: 0.5rem; }

.mini-stat {
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.5rem 0.6rem;
    background: var(--card-strong);
}

.mini-stat span {
    display: block;
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 0.68rem;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--muted);
}

.mini-stat b { font-family: 'Space Grotesk', sans-serif; font-size: 0.95rem; }

[data-testid="stChatMessage"] {
    background: var(--chat-bg);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 0.35rem 0.5rem;
    animation: rise 380ms ease-out;
}

[data-testid="stChatInput"] textarea { font-family: 'IBM Plex Sans', sans-serif; }

.stButton > button, .stDownloadButton > button {
    border-radius: 12px;
    border: 1px solid var(--border);
    transition: transform 160ms ease, box-shadow 160ms ease, border-color 160ms ease;
}

.stButton > button:hover {
    transform: translateY(-1px);
    border-color: var(--accent);
    box-shadow: 0 8px 22px var(--glow);
}

.footer {
    position: fixed;
    left: 0;
    right: 0;
    bottom: 0;
    z-index: 999;
    padding: 8px 16px;
    background: var(--footer-bg);
    border-top: 1px solid var(--border);
    backdrop-filter: blur(10px);
    font-family: 'IBM Plex Sans', sans-serif;
    color: var(--muted);
    text-align: center;
    font-size: 0.85rem;
}

.footer a { color: inherit; font-weight: 600; text-decoration: none; }
.footer a:hover { text-decoration: underline; }

/* --- Motion -------------------------------------------------------------- */
@keyframes aurora {
    0%   { transform: translate3d(-3%, -2%, 0) scale(1);    }
    50%  { transform: translate3d(2%, 3%, 0) scale(1.06);   }
    100% { transform: translate3d(4%, -3%, 0) scale(1.02);  }
}

/* The dotted map drifts and fades at the seam, then restarts, so it never
   shows a visible jump on a circular (clipped) sphere. */
@keyframes globe-spin {
    0%   { transform: translateX(0);      opacity: 0.35; }
    12%  { opacity: 1; }
    88%  { opacity: 1; }
    100% { transform: translateX(-50%);   opacity: 0.35; }
}

@keyframes grid-drift {
    from { background-position: 0 0, 0 0; }
    to   { background-position: 52px 0, 0 0; }
}

@keyframes orbit { to { transform: rotate(360deg); } }

@keyframes ping {
    0%   { box-shadow: 0 0 0 0 rgba(18, 184, 134, 0.55); }
    70%  { box-shadow: 0 0 0 9px rgba(18, 184, 134, 0);  }
    100% { box-shadow: 0 0 0 0 rgba(18, 184, 134, 0);    }
}

@keyframes flow-text {
    to { background-position: 280% center; }
}

@keyframes rise {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: translateY(0);    }
}

/* --- Responsive ---------------------------------------------------------- */
@media (max-width: 900px) {
    .hero { grid-template-columns: minmax(0, 1fr); }
    .globe-stage { width: min(70vw, 210px); order: 2; }
    .hero .lede { max-width: none; }
}

@media (max-width: 640px) {
    .hero { border-radius: 18px; padding: 1rem; }
    .hero h1 { letter-spacing: -0.025em; }
    .chips { gap: 0.4rem; }
    .chip { font-size: 0.74rem; padding: 0.28rem 0.6rem; }
    .globe-stage { width: min(62vw, 190px); }
    .mini-stats { grid-template-columns: 1fr; }
    .footer { font-size: 0.78rem; padding: 6px 10px; }
    [data-testid="stMainBlockContainer"] { padding-bottom: 96px; }
}

@media (prefers-reduced-motion: reduce) {
    .stApp::before,
    .globe-map,
    .globe-grid,
    .globe-orbit,
    .eyebrow .pulse-dot,
    .hero h1 .grad,
    .hero, .panel, [data-testid="stChatMessage"] {
        animation: none !important;
    }
}
"""


def _inject_styles() -> None:
    st.html(f"<style>{APP_CSS}</style>")


# --- Animated globe built from the real corpus -------------------------------
def _globe_uri(docs: list[dict], max_points: int = 4200) -> str:
    """Equirectangular dot map of every epicenter, as a data-URI SVG.

    The map is painted as a repeating CSS background rather than inline SVG,
    because Streamlit sanitises inline ``<svg>``. One path keeps the payload
    small even for a 10k-event corpus, and the picture is literally the
    earthquake record: land shows up because plates move there.
    """
    points: list[tuple[int, int]] = []
    hot: list[tuple[int, int, float]] = []
    for doc in docs:
        meta = doc.get("meta") or {}
        lat, lon = meta.get("lat"), meta.get("lon")
        if lat is None or lon is None:
            continue
        try:
            x = int((float(lon) + 180.0) / 360.0 * 1000.0)
            y = int((90.0 - float(lat)) / 180.0 * 1000.0)
        except (TypeError, ValueError):
            continue
        points.append((x, y))
        mag = meta.get("mag")
        if isinstance(mag, (int, float)) and mag >= 6.0:
            hot.append((x, y, float(mag)))

    if not points:
        return ""

    if len(points) > max_points:
        step = len(points) / max_points
        points = [points[int(i * step)] for i in range(max_points)]

    path = "".join(f"M{x} {y}h6v6h-6z" for x, y in points)
    circles = "".join(
        f'<circle cx="{x}" cy="{y}" r="{round(9.0 + (mag - 6.0) * 5.0, 1)}" fill="#ffc266"/>'
        for x, y, mag in hot[:40]
    )
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 1000">'
        f'<path fill="#c6ecff" opacity="0.9" d="{path}"/>{circles}</svg>'
    )
    return "data:image/svg+xml;charset=utf-8," + urllib.parse.quote(svg, safe="")


def _globe_uri_cached(doc_count: int | None) -> str:
    cache_key = f"globe::{doc_count}"
    if st.session_state.get("globe_key") == cache_key:
        return st.session_state.get("globe_uri", "")
    try:
        uri = _globe_uri(load_docs_jsonl())
    except Exception:
        uri = ""
    st.session_state["globe_key"] = cache_key
    st.session_state["globe_uri"] = uri
    return uri


def _hero(status: dict) -> str:
    docs = status.get("doc_count")
    chips = [
        (f"{docs:,}" if isinstance(docs, int) else "—", "events indexed"),
        (status.get("feed_updated") or "—", "feed updated"),
        (f"{status.get('age_minutes', '—')} min", "index age"),
        ("hybrid + rerank", "retrieval"),
    ]
    chip_html = "".join(f'<span class="chip"><b>{value}</b>{label}</span>' for value, label in chips)
    globe = _globe_uri_cached(docs)
    map_layer = f'<div class="globe-map" style="background-image:url({globe})"></div>' if globe else ""
    return f"""
    <section class="hero">
        <div class="hero-copy">
            <span class="eyebrow"><span class="pulse-dot"></span>live · USGS KML feed</span>
            <h1>Seismic <span class="grad">Reporter</span></h1>
            <p class="lede">Grounded answers over the last 30 days of global earthquakes — semantic
            vectors fused with BM25, re-ranked by a cross-encoder, guarded on the way in and out,
            and scored by a deterministic 60-question evaluation.</p>
            <div class="chips">{chip_html}</div>
        </div>
        <figure class="globe-stage">
            <div class="globe-orbit"></div>
            <div class="globe">
                {map_layer}
                <div class="globe-grid"></div>
                <div class="globe-shade"></div>
            </div>
            <figcaption class="globe-caption">epicenters · last 30 days</figcaption>
        </figure>
    </section>
    """


_inject_styles()

# --- Sidebar: retrieval controls, data freshness, evaluation -----------------
with st.sidebar:
    st.markdown("### Retrieval settings")
    k_value = st.slider("Chunks to retrieve (k)", 1, 10, config.RETRIEVAL_K)
    use_rerank = st.toggle("Cross-encoder re-ranking", value=config.RERANK_ENABLED)
    use_guardrails = st.toggle("Guardrails", value=config.GUARDRAILS_ENABLED)

    status = index_status()
    st.markdown("### Data freshness")
    st.html(
        f"""
        <div class="mini-stats">
            <div class="mini-stat"><span>documents</span><b>{status.get('doc_count') or '—'}</b></div>
            <div class="mini-stat"><span>source</span><b>{(status.get('source') or '—').title()}</b></div>
            <div class="mini-stat"><span>feed updated</span><b>{status.get('feed_updated') or '—'}</b></div>
            <div class="mini-stat"><span>index age</span><b>{status.get('age_minutes')} min</b></div>
        </div>
        """
    )
    if st.button("Refresh live feed + rebuild index", use_container_width=True):
        with st.spinner("Fetching the newest USGS KML feed and rebuilding both indexes..."):
            try:
                fresh = refresh_index()
                st.success(
                    f"Indexed {fresh['doc_count']} events (feed updated {fresh.get('feed_updated')})."
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Refresh failed: {exc}")

    st.markdown("### Evaluation")
    report_path = config.EVAL_REPORT_PATH
    if os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8") as handle:
            saved_report = json.load(handle)
        metrics = saved_report.get("metrics", {})
        st.caption(
            f"Last run: {saved_report.get('n_questions')} questions | faithfulness "
            f"{metrics.get('faithfulness')} | relevance {metrics.get('answer_relevance')} | "
            f"recall {metrics.get('context_recall')}"
        )
    if st.button("Run 10-question smoke evaluation", use_container_width=True):
        from src.evaluate import run_eval

        with st.spinner("Running retrieval-only evaluation (no LLM cost)..."):
            try:
                report = run_eval(limit=10, generator="extractive")
                st.success(
                    f"faithfulness {report['metrics']['faithfulness']} | "
                    f"relevance {report['metrics']['answer_relevance']} | "
                    f"recall {report['metrics']['context_recall']}"
                )
            except Exception as exc:
                st.error(f"Evaluation failed: {exc}")

# --- Main ---------------------------------------------------------------
st.html(_hero(index_status()))

toolbar_left, toolbar_right = st.columns([0.7, 0.3], vertical_alignment="center")
with toolbar_left:
    st.markdown(
        "<p class='small-note'>Ask about magnitude, region, depth or tsunami flags — every answer "
        "cites the events it used.</p>",
        unsafe_allow_html=True,
    )
with toolbar_right:
    st.toggle("How it works", key="show_about")

if st.session_state.show_about:
    st.html(
        """
        <section class="panel">
            <h3>How it works</h3>
            <ul style="margin:0; padding-left:1.1rem; color:var(--muted); font-family:'IBM Plex Sans', sans-serif; line-height:1.75;">
                <li><strong>Realtime ingestion:</strong> the USGS all-month KML feed (the same file bundled in the repo) is parsed into structured event records.</li>
                <li><strong>Hybrid retrieval:</strong> FAISS dense vectors and Okapi BM25 are fused with Reciprocal Rank Fusion, then re-ranked by a cross-encoder.</li>
                <li><strong>Guardrails:</strong> prompt-injection, toxic and out-of-scope inputs are blocked; answers with unsupported numbers are withheld.</li>
                <li><strong>Evaluation:</strong> 60 deterministic question/context pairs score faithfulness, answer relevance and context recall.</li>
            </ul>
        </section>
        """
    )

index_state = index_status()
if not index_state["ready"]:
    # First run only: the corpus must exist before the chat can answer anything.
    with st.spinner("Building the first hybrid index from the KML feed (one-time, a few minutes on CPU)..."):
        try:
            built = ensure_index_fresh()
            st.info(f"Indexed {built.get('doc_count')} events from the {built.get('source')} feed.")
        except Exception as exc:
            st.error(f"Could not build the index: {exc}")
else:
    # Refreshes run on the scheduler thread so page loads never block on re-embedding.
    st.caption(
        f"{index_state['doc_count']} events · feed updated {index_state['feed_updated']} · "
        f"index age {index_state['age_minutes']} min · auto-refresh every "
        f"{index_state['refresh_minutes']} min"
    )

if not os.getenv("GROQ_API_KEY"):
    st.error("GROQ_API_KEY is not configured. Set it in Streamlit Cloud secrets or environment variables.")

st.markdown(
    "<p class='small-note'>Try: “Which earthquake was the strongest this month?”, "
    "“How many quakes were above magnitude 5?”, “Did the Alaska tsunami flag trigger?”</p>",
    unsafe_allow_html=True,
)

for turn in st.session_state.chat_history:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        diagnostics = turn.get("diagnostics") or {}
        output_guard = diagnostics.get("output_guardrail") or {}
        if output_guard and not output_guard.get("grounded"):
            st.warning(f"Output guard: {output_guard.get('verdict')} (coverage {output_guard.get('coverage')})")
        if turn.get("sources"):
            with st.expander(f"Sources ({len(turn['sources'])})"):
                for source in turn["sources"]:
                    meta = source.get("meta") or {}
                    scores = source.get("scores") or {}
                    st.markdown(
                        f"- **{source.get('id')}** · M{meta.get('mag')} · {meta.get('place')} · "
                        f"{meta.get('time_utc')} · depth {meta.get('depth_km')} km  \n"
                        f"  <span class='small-note'>dense {scores.get('dense')} · bm25 {scores.get('bm25')} · "
                        f"[USGS details]({meta.get('url')})</span>",
                        unsafe_allow_html=True,
                    )
        retrieval = diagnostics.get("retrieval") or {}
        st.caption(
            f"{turn['time']} · {retrieval.get('rerank_mode', 'n/a')} · "
            f"answer: {diagnostics.get('answer_path', 'llm')} · "
            f"{diagnostics.get('latency_ms', '?')} ms · {retrieval.get('returned', 0)} chunks"
        )

question = st.chat_input("Ask about recent seismic activity...")
if question and question.strip():
    if not os.getenv("GROQ_API_KEY"):
        st.error("Set GROQ_API_KEY in Streamlit secrets or environment variables.")
    else:
        with st.chat_message("user"):
            st.write(question)
        with st.spinner("Retrieving with hybrid search, re-ranking, then generating..."):
            result = query_rag(
                question,
                k=k_value,
                use_rerank=use_rerank,
                use_guardrails=use_guardrails,
            )
        if result.get("error"):
            st.error(result["error"])
        with st.chat_message("assistant"):
            st.write(result["answer"])
        st.session_state.chat_history.append(
            {
                "question": question,
                "answer": result["answer"],
                "sources": result.get("sources", []),
                "diagnostics": result.get("diagnostics", {}),
                "time": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
            }
        )
        st.rerun()

st.html(
    f"""
    <div class="footer">
        &copy; {datetime.now().year} {AUTHOR_NAME} ·
        <a href="{REPO_URL}" target="_blank" rel="noopener">GitHub repository</a>
    </div>
    """
)
