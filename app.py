"""Streamlit demo: Attribution-Aware RAG for Scientific QA.

Run:  streamlit run app.py
"""
from __future__ import annotations

import copy
import hashlib
import html
import json
import os
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config

st.set_page_config(page_title="Attribution-Aware RAG", page_icon="🔎", layout="wide",
                   initial_sidebar_state="expanded")

# Dark-mode chart palette (validated categorical order, dark steps) + status colours
C_BLUE, C_ORANGE, C_AQUA, C_YELLOW = "#3987e5", "#d95926", "#199e70", "#c98500"
GOOD, WARN, BAD, MUTED, GRID = "#22c55e", "#fab219", "#ef4444", "#9aa3b8", "#252b3d"
VERDICT = {"supported": ("good", "✓ Supported"), "neutral": ("warn", "~ Not entailed"),
           "contradicted": ("bad", "✗ Contradicted"), "uncited": ("bad", "∅ No citation")}


# ====================================================================== cached loaders
def load_css() -> str:
    return (config.ASSETS_DIR / "style.css").read_text()


@st.cache_data(show_spinner=False)
def load_json(path: str) -> dict | None:
    from pathlib import Path
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_eval_rows() -> list[dict]:
    p = config.EVAL_ROWS_PATH
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


@st.cache_data(show_spinner=False)
def load_subset() -> dict:
    from src.data_loader import load_subset as _ls
    return _ls()


@st.cache_resource(show_spinner="Loading retrieval and NLI models (first run only)…")
def warm_models() -> bool:
    from src.detector import load_detector
    from src.indexer import get_embedder
    from src.verifier import get_nli
    get_embedder()
    get_nli()
    load_detector()
    return True


@st.cache_data(show_spinner="Parsing PDF…")
def parse_uploaded(data: bytes, name: str) -> dict:
    from src.pdf_ingest import parse_pdf
    path = config.UPLOAD_DIR / f"{hashlib.sha1(data).hexdigest()[:10]}_{re.sub(r'[^A-Za-z0-9_.-]', '_', name)}"
    path.write_bytes(data)
    return parse_pdf(path)


def demo_cache() -> dict:
    return load_json(str(config.DEMO_CACHE_PATH)) or {"items": [], "pdf_papers": {}}


# ====================================================================== helpers
def esc(s) -> str:
    return html.escape(str(s))


def pct(v, d=0) -> str:
    return "–" if v is None else f"{100 * v:.{d}f}%"


def plot_layout(fig: go.Figure, height: int = 320, **kw) -> go.Figure:
    base = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                height=height, margin=dict(l=10, r=10, t=40, b=10), font=dict(family="Inter", color="#e7e9ef"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), hoverlabel=dict(font_family="Inter"))
    fig.update_layout(**{**base, **kw})
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return fig


def metric_card(label: str, value: str, sub: str = "", danger: bool = False) -> str:
    return (f'<div class="metric{" danger" if danger else ""}"><div class="label">{esc(label)}</div>'
            f'<div class="value">{esc(value)}</div><div class="sub">{esc(sub)}</div></div>')


def highlight_overlap(passage: str, claim: str) -> str:
    """Escape the passage and <mark> the content words it shares with the claim."""
    from src.text_utils import STOPWORDS, normalize_answer
    keep = {w for w in normalize_answer(claim).split() if w not in STOPWORDS and len(w) > 2}
    out = []
    for tok in re.split(r"(\s+)", passage):
        n = normalize_answer(tok)
        out.append(f"<mark>{esc(tok)}</mark>" if n and n in keep else esc(tok))
    return "".join(out)


def note(n_eval: int | None, n_abl: int | None) -> None:
    st.markdown(f'<div class="note">ℹ️ Results on a {n_eval or config.N_EVAL}-question evaluation set '
                f'({n_abl or config.N_ABLATION} for ablations)</div>', unsafe_allow_html=True)


def friendly(fn, *a, **k):
    """Run a tab renderer; show a friendly message instead of a traceback."""
    try:
        fn(*a, **k)
    except Exception as e:  # noqa: BLE001
        if os.getenv("ATTRIB_DEBUG"):
            raise
        st.error(f"Something went wrong while rendering this section ({type(e).__name__}). "
                 "Try another question or reload the page.")


# ====================================================================== sidebar
def sidebar() -> dict:
    sb = st.sidebar
    sb.markdown('<div class="sidebar-brand">🔎 Attribution-Aware RAG</div>'
                '<div class="muted">Scientific QA with verified citations</div>', unsafe_allow_html=True)
    sb.divider()
    demo = sb.toggle("Demo mode (cached, offline)", value=True, key="demo_mode",
                     help="Answers come from the precomputed cache — no API key or network needed.")
    source = sb.radio("Paper source", ["QASPER library", "Upload your own PDF"], key="paper_source", horizontal=False)

    paper = None
    if source == "QASPER library":
        papers = load_subset()["papers"]
        ids = list(papers)
        if st.session_state.get("paper_id") not in ids:
            st.session_state["paper_id"] = (demo_cache()["items"] or [{"paper_id": ids[0]}])[0]["paper_id"] \
                if demo_cache()["items"] and demo_cache()["items"][0]["source"] == "qasper" else ids[0]
        pid = sb.selectbox("Paper", ids, key="paper_id", format_func=lambda i: papers[i]["title"][:70])
        paper = papers[pid]
    else:
        cached = demo_cache().get("pdf_papers", {})
        opts = list(cached)
        up = sb.file_uploader("Upload a research paper (PDF)", type=["pdf"])
        if up is not None:
            try:
                paper = parse_uploaded(up.getvalue(), up.name)
            except Exception:  # noqa: BLE001
                sb.error("Could not read that PDF. Is it a scanned image? Try another file.")
        elif opts:
            pid = sb.selectbox("Cached PDF", opts, format_func=lambda i: cached[i]["title"][:70])
            paper = cached[pid]
        else:
            sb.info("Upload a PDF to start.")
    if paper:
        with sb.expander("Abstract preview", expanded=False):
            st.caption(paper["title"])
            st.write(paper["abstract"][:900] + ("…" if len(paper["abstract"]) > 900 else ""))

    sb.divider()
    sb.markdown("**Retrieval & verification**")
    disabled = demo
    mode = sb.selectbox("Retrieval mode", list(config.RETRIEVAL_MODES), index=2, disabled=disabled)
    k = sb.slider("Top-k passages", 2, 10, config.TOP_K, disabled=disabled)
    alpha = sb.slider("Hybrid α (BM25 weight)", 0.0, 1.0, config.ALPHA, 0.1, disabled=disabled or mode != "hybrid")
    thr = sb.slider("NLI threshold", 0.1, 0.9, config.NLI_THRESHOLD, 0.05,
                    help="A claim is 'supported' when entailment probability ≥ this value.")
    if demo:
        sb.caption("Demo mode uses the cached default settings (hybrid, k=5, α=0.5). "
                   "The NLI threshold is re-applied live.")
    has_key = bool(config.GROQ_API_KEY or config.GEMINI_API_KEY)
    sb.divider()
    sb.caption(f"LLM: {'🟢 ' + ('Groq · ' + config.GROQ_MODEL if config.GROQ_API_KEY else 'Gemini · ' + config.GEMINI_MODEL) if has_key else '⚪ no API key (cache only)'}")
    return {"demo": demo, "paper": paper, "mode": mode if not demo else "hybrid", "k": k if not demo else config.TOP_K,
            "alpha": alpha if not demo else config.ALPHA, "thr": thr, "has_key": has_key}


# ====================================================================== ask tab
def find_question(paper: dict, question: str) -> dict | None:
    if paper.get("source") != "qasper":
        return None
    for q in load_subset()["questions"]:
        if q["paper_id"] == paper["paper_id"] and q["question"].strip().lower() == question.strip().lower():
            return q
    return None


def sample_questions(paper: dict) -> list[str]:
    items = [i["question"] for i in demo_cache()["items"] if i["paper_id"] == paper["paper_id"]]
    if paper.get("source") == "qasper":
        items += [q["question"] for q in load_subset()["questions"] if q["paper_id"] == paper["paper_id"]]
    else:
        from scripts.precompute_demo import PDF_QUESTIONS
        items += PDF_QUESTIONS if paper["paper_id"] in demo_cache().get("pdf_papers", {}) else [
            "What is the main contribution of this paper?", "Which datasets are used for evaluation?"]
    return list(dict.fromkeys(items))[:5]


def get_result(paper: dict, question: str, opts: dict, status) -> dict | None:
    """Demo cache first; otherwise run the pipeline (LLM calls come from the disk cache when offline)."""
    from src.llm import LLMUnavailable, get_llm
    from src.pipeline import Settings, answer_question

    if opts["demo"]:
        for it in demo_cache()["items"]:
            if it["paper_id"] == paper["paper_id"] and it["question"].strip().lower() == question.strip().lower():
                for s in ("Retrieving", "Generating", "Verifying", "Detector scoring"):
                    status.write(f"✓ {s} (cached)")
                return copy.deepcopy(it["result"])
    warm_models()
    settings = Settings(k=opts["k"], mode=opts["mode"], alpha=opts["alpha"], nli_threshold=opts["thr"])
    try:
        res = answer_question(paper, question, settings, get_llm(offline=opts["demo"]),
                              on_step=lambda s: status.write(f"⏳ {s}…"))
    except LLMUnavailable:
        status.update(label="Not available offline", state="error")
        st.warning("This question isn't in the offline cache. Pick one of the sample questions, or turn off "
                   "**Demo mode** (needs `GROQ_API_KEY` or `GEMINI_API_KEY` in `.env`).")
        return None
    except Exception as e:  # noqa: BLE001
        status.update(label="Something went wrong", state="error")
        msg = str(e).lower()
        hint = "The LLM provider is rate-limiting us — wait a minute and retry." if "rate" in msg or "429" in msg \
            else "Please try again or pick another question."
        st.error(f"Could not answer this question. {hint}")
        return None
    q = find_question(paper, question)
    if q:
        from src.evaluator import gold_check
        from src.indexer import build_index
        res["gold"] = gold_check(res, q, build_index(paper, settings.strategy).passages)
    return res


def featured_scenarios() -> None:
    items = demo_cache()["items"]
    if not items:
        return
    icons = {"Right answer, wrong reason": "⚠️", "Unanswerable (correct abstention)": "🚫", "Fully supported": "✅",
             "Uploaded PDF": "📄", "Wrong answer": "❌"}
    labels = [f"{icons.get(i['tag'], '💬')} {i['tag']}" for i in items]

    def on_pick():
        idx = st.session_state.get("scenario")
        if idx is None:
            return
        it = items[idx]
        if it["source"] == "qasper":
            st.session_state["paper_source"] = "QASPER library"
            st.session_state["paper_id"] = it["paper_id"]
        else:
            st.session_state["paper_source"] = "Upload your own PDF"
        st.session_state["question"] = it["question"]
        st.session_state["auto_run"] = True
        st.session_state["sel"] = None

    st.markdown('<div class="muted" style="margin-bottom:4px">Featured demo scenarios</div>', unsafe_allow_html=True)
    st.pills("Featured scenarios", list(range(len(items))), format_func=lambda i: labels[i], key="scenario",
             on_change=on_pick, label_visibility="collapsed")


def render_ask(opts: dict) -> None:
    paper = opts["paper"]
    if opts["demo"]:
        featured_scenarios()
    if not paper:
        st.info("Choose a paper in the sidebar to begin.")
        return
    st.markdown(f'<div class="card"><h4>Selected paper</h4><div style="font-weight:700;font-size:1.05rem">'
                f'{esc(paper["title"])}</div><div class="muted">{"QASPER" if paper.get("source") == "qasper" else "Uploaded PDF"}'
                f' · {len(paper["paragraphs"])} paragraphs</div></div>', unsafe_allow_html=True)

    def on_sample():
        if st.session_state.get("sample"):
            st.session_state["question"] = st.session_state["sample"]
            st.session_state["sel"] = None

    c1, c2 = st.columns([5, 1])
    question = c1.text_input("Ask a question about this paper", key="question",
                             placeholder="e.g. Which datasets do they evaluate on?", label_visibility="collapsed")
    ask = c2.button("Ask  →", type="primary", width="stretch")
    samples = sample_questions(paper)
    if samples:
        st.pills("Sample questions", samples, key="sample", on_change=on_sample, label_visibility="collapsed")

    run_now = ask or st.session_state.pop("auto_run", False)
    if run_now and question.strip():
        with st.status("Answering…", expanded=False) as status:
            res = get_result(paper, question, opts, status)
            if res:
                status.update(label=f"Done — retrieved, generated, verified and scored "
                                    f"{len(res['claims'])} claim(s)", state="complete")
        if res:
            st.session_state["result"] = res
            st.session_state["sel"] = None
    elif run_now:
        st.warning("Type a question first.")

    res = st.session_state.get("result")
    if res and res["paper_id"] == paper["paper_id"]:
        render_result(res, opts)


def render_result(res: dict, opts: dict) -> None:
    from src.pipeline import trust_score
    from src.verifier import apply_threshold
    res = copy.deepcopy(res)
    apply_threshold(res["claims"], opts["thr"])
    gold = res.get("gold")

    # ---- 3-dimension verdict
    if gold and not gold["all_unanswerable"]:
        att = all(c["supported"] for c in res["claims"]) if res["claims"] and not res["unanswerable"] else None

        def pill(name, ok):
            cls, mark = ("na", "–") if ok is None else (("ok", "✓") if ok else ("no", "✗"))
            return f'<span class="pill {cls}">{name} {mark}</span>'
        st.markdown('<div class="pills">' + pill("Answer", gold["answer_correct"]) +
                    pill("Retrieval", gold["retrieval_correct"]) + pill("Attribution", att) + "</div>",
                    unsafe_allow_html=True)
        if gold["answer_correct"] and att is False:
            st.markdown('<div class="rawr-banner">⚠️ Right answer, wrong reason — the answer matches the expert '
                        'answer, but at least one citation does not support its claim.</div>', unsafe_allow_html=True)

    if res["unanswerable"]:
        ok = gold and gold["all_unanswerable"]
        st.markdown('<div class="unans"><div class="big">🚫 UNANSWERABLE</div><div class="small">The retrieved '
                    'passages do not contain the answer, so the system abstained instead of guessing.'
                    + (' <b style="color:#4ade80">Experts agree: this question is unanswerable.</b>' if ok else '')
                    + '</div></div>', unsafe_allow_html=True)
        st.write("")
        render_retrieval(res)
        if gold:
            render_gold(res, gold)
        return

    left, right = st.columns([1.55, 1], gap="large")
    with left:
        g1, g2 = st.columns([1.6, 1])
        conf = res.get("gen_confidence")
        g1.markdown(f'<div class="card"><h4>Answer</h4><div class="short-answer">{esc(res["short_answer"])}</div>'
                    f'<div class="muted">Generation confidence: {pct(conf)} '
                    f'({esc(res.get("confidence_source") or "n/a")}) · detector: {esc(res.get("detector_name", "–"))}'
                    f'</div></div>', unsafe_allow_html=True)
        with g2:
            render_gauge(trust_score(res))
        st.markdown('<div class="muted" style="margin:6px 0 8px">Claims — click a citation chip to inspect the '
                    'evidence</div>', unsafe_allow_html=True)
        for c in res["claims"]:
            render_claim(c, res)
    with right:
        render_inspector(res)
    render_retrieval(res)
    if gold:
        render_gold(res, gold)


def render_gauge(score: float | None) -> None:
    v = 0 if score is None else 100 * score
    color = GOOD if v >= 70 else WARN if v >= 40 else BAD
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=v, number={"suffix": "%", "font": {"size": 26}, "valueformat": ".0f"},
        title={"text": "Attribution Trust Score", "font": {"size": 13, "color": MUTED}},
        gauge={"axis": {"range": [0, 100], "tickcolor": MUTED}, "bar": {"color": color, "thickness": 0.28},
               "bgcolor": "#1a1f2e", "borderwidth": 0,
               "steps": [{"range": [0, 40], "color": "rgba(239,68,68,.12)"}, {"range": [40, 70], "color": "rgba(250,178,25,.10)"},
                         {"range": [70, 100], "color": "rgba(34,197,94,.10)"}]}))
    st.plotly_chart(plot_layout(fig, height=210, margin=dict(l=28, r=28, t=48, b=8)), width="stretch",
                    config={"displayModeBar": False})


def render_claim(c: dict, res: dict) -> None:
    cls, vlabel = VERDICT[c["verdict"]]
    ent = c["nli"]["entailment"]
    if c.get("detector_prob") is None:
        det = ""
    elif c.get("flagged"):
        det = f'<span class="badge bad">⚑ Flagged: likely unsupported · {c["detector_prob"]:.0%}</span>'
    else:
        det = f'<span class="badge good">🛡 Reliable · {1 - c["detector_prob"]:.0%}</span>'
    conf = "" if c["uncited"] else f'<span class="badge neutral">entailment {ent:.0%}</span>'
    st.markdown(f'<div class="claim {c["verdict"]}"><div class="text">{esc(c["text"])}</div>'
                f'<div class="meta"><span class="badge {cls}">{vlabel}</span>{conf}{det}</div></div>',
                unsafe_allow_html=True)
    if c["cited"]:
        cols = st.columns(min(len(c["cited"]), 6) + 1)
        for j, pid in enumerate(c["cited"][:6]):
            sel = st.session_state.get("sel") == (c["idx"], pid)
            key = f"{'chipsel' if sel else 'chip'}_{c['idx']}_{pid}"
            if cols[j].button(f"[{pid}]", key=key):
                st.session_state["sel"] = (c["idx"], pid)
                st.rerun()
    st.write("")


def render_inspector(res: dict) -> None:
    sel = st.session_state.get("sel")
    claims = {c["idx"]: c for c in res["claims"]}
    if not sel or sel[0] not in claims:
        first = next((c for c in res["claims"] if c["cited"]), None)
        if not first:
            st.markdown('<div class="card"><h4>Evidence inspector</h4><div class="muted">No claim has a valid '
                        'citation.</div></div>', unsafe_allow_html=True)
            return
        sel = (first["idx"], first.get("detector_pid") or first["cited"][0])
    c, pid = claims[sel[0]], sel[1]
    p = next((x for x in res["retrieved"] if x["pid"] == pid), None)
    if p is None:
        return
    nli = c["nli_all"].get(pid, c["nli"])
    e, n, ctr = nli["entailment"], nli["neutral"], nli["contradiction"]
    window = nli.get("window")
    is_gold = (res.get("gold") or {}).get("retrieved_is_gold", {}).get(pid)
    gold_tag = "" if is_gold is None else (' · <span style="color:#4ade80">expert evidence ✓</span>' if is_gold
                                           else ' · <span style="color:#fca5a5">not expert evidence ✗</span>')
    feats = c.get("top_features") or []
    score = (c.get("citation_scores") or {}).get(pid, {})
    feat_html = "".join(
        f'<div class="feat"><span>{esc(f["label"])} <span class="muted">= {f["value"]:.2f}</span></span>'
        f'<span class="{"dir-up" if f["effect"] > 0 else "dir-down"}">{"▲ risk" if f["effect"] > 0 else "▼ risk"} '
        f'{abs(f["effect"]):.2f}</span></div>' for f in feats)
    prob = score.get("prob", c.get("detector_prob"))
    st.markdown(
        f'<div class="card inspector"><h4>Evidence inspector · [{pid}] · rank {p["rank"]}</h4>'
        f'<div class="section-tag">§ {esc(p["section"])}</div>{gold_tag}'
        f'<div class="muted" style="margin:4px 0 8px">Claim: “{esc(c["text"])}”</div>'
        f'<div class="passage">{highlight_overlap(p["text"], c["text"])}</div>'
        + (f'<div class="muted" style="margin-top:8px;font-size:.78rem">Best-matching span (scored by NLI)</div>'
           f'<div class="passage" style="max-height:120px;border-color:rgba(124,131,255,.45)">{esc(window)}</div>'
           if window and window != p["text"] else "") +
        f'<div style="margin-top:12px;font-weight:700;font-size:.85rem">NLI (passage ⟹ claim)</div>'
        f'<div class="nli-bar"><div style="width:{e * 100:.1f}%;background:{GOOD}"></div>'
        f'<div style="width:{n * 100:.1f}%;background:{WARN}"></div><div style="width:{ctr * 100:.1f}%;background:{BAD}"></div></div>'
        f'<div class="legend-row"><span style="--c:{GOOD}">entail {e:.0%}</span><span style="--c:{WARN}">neutral {n:.0%}</span>'
        f'<span style="--c:{BAD}">contradict {ctr:.0%}</span></div>'
        f'<div style="margin-top:14px;font-weight:700;font-size:.85rem">Detector: P(unsupported) = '
        f'{"–" if prob is None else f"{prob:.0%}"} <span class="muted">(threshold {res.get("detector_threshold", 0):.2f})</span></div>'
        f'<div class="muted" style="font-size:.78rem;margin-bottom:4px">Top features behind the decision</div>{feat_html}'
        f'</div>', unsafe_allow_html=True)


def render_retrieval(res: dict) -> None:
    with st.expander("🔍 Retrieval inspector — BM25 vs dense vs hybrid scores for the top-k", expanded=False):
        r = res["retrieved"]
        bm = np.array([p["bm25"] for p in r])
        bm_n = bm / bm.max() if bm.max() > 0 else bm
        x = [f'{p["pid"]} · {p["section"][:18]}' for p in r]
        fig = go.Figure()
        fig.add_bar(name="BM25 (scaled to top-k max)", x=x, y=bm_n, marker_color=C_BLUE,
                    customdata=bm, hovertemplate="BM25 raw %{customdata:.2f}<extra></extra>")
        fig.add_bar(name="Dense (cosine)", x=x, y=[p["dense"] for p in r], marker_color=C_ORANGE,
                    hovertemplate="cosine %{y:.3f}<extra></extra>")
        fig.add_bar(name="Hybrid", x=x, y=[p["hybrid"] for p in r], marker_color=C_AQUA,
                    hovertemplate="hybrid %{y:.3f}<extra></extra>")
        plot_layout(fig, height=320, barmode="group", bargap=0.25, bargroupgap=0.08)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        cited = {pid for c in res["claims"] for pid in c["cited"]}
        st.dataframe(pd.DataFrame([{"Rank": p["rank"], "Passage": p["pid"], "Section": p["section"],
                                    "Cited": "●" if p["pid"] in cited else "", "BM25": round(p["bm25"], 2),
                                    "Dense": round(p["dense"], 3), "Hybrid": round(p["hybrid"], 3),
                                    "Text": p["text"][:140] + "…"} for p in r]),
                     hide_index=True, width="stretch")


def render_gold(res: dict, gold: dict) -> None:
    with st.expander("🧪 Gold Evidence Check (QASPER expert annotations)", expanded=True):
        a, b = st.columns(2)
        a.markdown(f'<div class="card"><h4>Expert answer(s)</h4>' +
                   "".join(f"<div>• {esc(g)}</div>" for g in gold["gold_answers"][:3]) +
                   f'<div class="muted" style="margin-top:6px">type: {esc(gold["answer_type"])}</div></div>',
                   unsafe_allow_html=True)
        b.markdown(f'<div class="card"><h4>Our answer</h4><div>{esc(res["short_answer"])}</div>'
                   f'<div class="muted" style="margin-top:6px">token-F1 vs best expert answer: '
                   f'{gold["answer_f1"]:.2f} → {"correct ✓" if gold["answer_correct"] else "incorrect ✗"}</div></div>',
                   unsafe_allow_html=True)
        if gold["all_unanswerable"]:
            st.markdown('<div class="muted">All annotators marked this question unanswerable — there is no gold '
                        'evidence.</div>', unsafe_allow_html=True)
            return
        rows = "".join(
            f'<div class="ev"><span class="mark {"ok" if e["retrieved"] else "no"}">{"✓" if e["retrieved"] else "✗"}</span>'
            f'<div><b>[{e["pid"]}]</b> <span class="section-tag">{esc(e["section"])}</span><br>{esc(e["text"][:420])}'
            f'{"…" if len(e["text"]) > 420 else ""}</div></div>' for e in gold["gold_evidence"])
        st.markdown(f'<div class="card"><h4>Expert evidence · ✓ = retrieved in top-k</h4>{rows or "<div class=muted>Gold evidence could not be located in the parsed text (e.g. a table).</div>"}</div>',
                    unsafe_allow_html=True)
        ret = "".join(
            f'<span class="badge {"good" if ok else "neutral"}" style="margin-right:6px">{pid} {"✓ gold" if ok else "✗"}</span>'
            for pid, ok in gold["retrieved_is_gold"].items())
        st.markdown(f'<div class="card"><h4>Retrieved passages vs expert evidence</h4>{ret}</div>', unsafe_allow_html=True)


# ====================================================================== evaluation tab
def render_eval() -> None:
    s = load_json(str(config.EVAL_SUMMARY_PATH))
    if not s:
        st.info("No evaluation results yet. Run `python scripts/run_eval.py`.")
        return
    abl = load_json(str(config.ABLATIONS_PATH))
    note(s["n_questions"], abl["n_questions"] if abl else None)
    cols = st.columns(5)
    cards = [
        ("Answer F1", f'{s["answer"]["f1"]:.2f}', f'accuracy {pct(s["answer"]["accuracy"])} (F1≥{config.ANSWER_F1_CORRECT})'),
        ("Retrieval recall@k", f'{s["retrieval"]["recall_at_k"]:.2f}', f'precision@k {s["retrieval"]["precision_at_k"]:.2f}'),
        ("Attribution precision", pct(s["attribution"]["attribution_precision"]),
         f'coverage {pct(s["attribution"]["citation_coverage"])}'),
        ("Abstention recall", pct(s["abstention"]["recall"]), f'precision {pct(s["abstention"]["precision"])}'),
        ("Right answer, wrong reason", pct(s["rawr"]["rate_of_correct"]),
         f'{s["rawr"]["count"]} of {s["rawr"]["n_correct"]} correct answers'),
    ]
    for col, (l, v, sub) in zip(cols, cards):
        col.markdown(metric_card(l, v, sub, danger=l.startswith("Right")), unsafe_allow_html=True)
    st.write("")

    a, b = st.columns([1, 1.25], gap="large")
    with a:
        m = np.array(s["matrix"]["values"])
        tot = max(m.sum(), 1)
        names = [["Right answer<br>right reason", "<b>Right answer<br>WRONG REASON</b>"],
                 ["Wrong answer<br>supported cites", "Wrong answer<br>wrong reason"]]
        text = [[f"{names[i][j]}<br><b>{m[i, j]}</b> ({m[i, j] / tot:.0%})" for j in range(2)] for i in range(2)]
        fig = go.Figure(go.Heatmap(z=m, x=["Attribution ✓", "Attribution ✗"], y=["Answer ✓", "Answer ✗"],
                                   text=text, texttemplate="%{text}", textfont={"size": 13},
                                   colorscale=[[0, "#131a2b"], [1, "#2a5bd7"]], showscale=False,
                                   hovertemplate="%{y} · %{x}: %{z}<extra></extra>", xgap=4, ygap=4))
        fig.add_shape(type="rect", x0=0.5, x1=1.5, y0=-0.5, y1=0.5, line=dict(color=BAD, width=4))
        plot_layout(fig, height=360, title=dict(text=f"Answer × Attribution (n={tot} answered)", font=dict(size=14)))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.caption("The red quadrant is the dangerous one: the answer looks verified but its citation does not "
                   "support it.")
    with b:
        ch = s.get("characterization") or {}
        labels = {"answer_type": "Answer type", "question_length": "Question length", "cited_section": "Cited section",
                  "gold_evidence_retrieved": "Gold evidence retrieved?", "num_claims": "# claims in answer"}
        keys = [k for k in labels if ch.get(k)]
        if keys:
            k = st.segmented_control("Characterise failures by", keys, format_func=lambda x: labels[x],
                                     default=keys[0], key="char_key") or keys[0]
            d = ch[k]
            fig = go.Figure(go.Bar(x=[r["bucket"] for r in d], y=[r["rate"] for r in d], marker_color=C_ORANGE,
                                   text=[f'{r["rate"]:.0%} (n={r["n"]})' for r in d], textposition="outside",
                                   hovertemplate="%{x}: %{y:.0%}<extra></extra>"))
            plot_layout(fig, height=330, title=dict(text="P(attribution wrong | answer right)", font=dict(size=14)))
            fig.update_yaxes(range=[0, 1.15], tickformat=".0%")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            st.caption("n = number of correct answers in the bucket; small buckets are noisy.")

    st.markdown("#### Right answer, wrong reason — browse examples")
    rows = [r for r in load_eval_rows() if r.get("answer_correct") and r.get("attribution_correct") is False]
    if not rows:
        st.caption("No examples in this run.")
    for r in rows:
        res = r["result"]
        with st.expander(f"❓ {r['question']}  ·  ours: {res['short_answer'][:60]}"):
            st.markdown(f"**Expert answer:** {esc(r['gold_answers'][0])}  \n**Our answer:** {esc(res['short_answer'])} "
                        f"(F1 {r['f1']:.2f})")
            by_pid = {p["pid"]: p for p in res["retrieved"]}
            for c in res["claims"]:
                cls, vlabel = VERDICT[c["verdict"]]
                cited = c["nli"].get("pid")
                passage = by_pid[cited]["text"] if cited in by_pid else "—"
                st.markdown(f'<div class="claim {c["verdict"]}"><div class="text">{esc(c["text"])}</div>'
                            f'<div class="meta"><span class="badge {cls}">{vlabel}</span>'
                            f'<span class="badge cite">{", ".join(c["cited"]) or "no citation"}</span>'
                            f'<span class="badge neutral">entail {c["nli"]["entailment"]:.0%}</span></div></div>',
                            unsafe_allow_html=True)
                if cited:
                    st.markdown(f'<div class="passage" style="margin:4px 0 10px"><b>Cited [{cited}] '
                                f'({esc(by_pid[cited]["section"])})</b><br>{esc(passage[:600])}</div>',
                                unsafe_allow_html=True)
            st.markdown("**Expert evidence:** " + (", ".join(r["gold_pids"]) or "not locatable"))


# ====================================================================== detector tab
def render_detector() -> None:
    rep = load_json(str(config.DETECTOR_REPORT_PATH))
    if not rep:
        st.info("No detector yet. Run `python scripts/train_detector.py`.")
        return
    s = load_json(str(config.EVAL_SUMMARY_PATH)) or {}
    abl = load_json(str(config.ABLATIONS_PATH))
    note(s.get("n_questions"), abl["n_questions"] if abl else None)
    best = rep["best_model"]
    bm = rep["models"][best]
    base = rep["models"]["NLI threshold (baseline)"]
    cols = st.columns(4)
    for col, (l, v, sub) in zip(cols, [
        ("Labeled citations", f'{rep["n_labeled"]}', f'{rep["n_unsupported"]} unsupported · {rep["n_supported"]} supported'),
        ("Paper-wise split", f'{len(rep["train_papers"])} / {len(rep["test_papers"])}',
         f'train / test papers · {rep["n_train"]} / {rep["n_test"]} citations'),
        (f"{best} recall", pct(bm["recall"]), f'baseline {pct(base["recall"])}'),
        (f"{best} PR-AUC", f'{bm["pr_auc"]:.2f}', f'baseline {base["pr_auc"]:.2f}'),
    ]):
        col.markdown(metric_card(l, v, sub), unsafe_allow_html=True)
    for w in rep.get("warnings", []):
        st.warning(w)
    st.write("")

    table = []
    for name, m in rep["models"].items():
        cv = rep["cv"].get(name, {})
        f = lambda k: f'{cv[k]["mean"]:.3f} ± {cv[k]["std"]:.3f}' if k in cv else "–"  # noqa: E731
        table.append({"Model": ("★ " if name == best else "") + name, "Threshold": round(m["threshold"], 2),
                      "Precision": round(m["precision"], 3), "Recall": round(m["recall"], 3), "F1": round(m["f1"], 3),
                      "PR-AUC": round(m["pr_auc"], 3), "CV PR-AUC (5-fold, by paper)": f("pr_auc"), "CV F1": f("f1")})
    st.markdown("#### Model comparison (held-out papers)")
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    st.caption("Baseline score = 1 − NLI entailment of the cited passage. 'Tuned τ' picks the baseline's threshold "
               "on the training papers for recall ≥ 80%, exactly like the ML models, so the rows are comparable.")

    a, b = st.columns(2, gap="large")
    with a:
        fig = go.Figure()
        colors = [MUTED, C_BLUE, C_ORANGE, C_AQUA, C_YELLOW]
        for i, (name, c) in enumerate(rep["pr_curves"].items()):
            fig.add_scatter(x=c["recall"], y=c["precision"], mode="lines", name=f'{name} (AP {rep["models"][name]["pr_auc"]:.2f})',
                            line=dict(color=colors[i % len(colors)], width=2, dash="dash" if "baseline" in name else "solid"))
        plot_layout(fig, height=360, title=dict(text="Precision–recall for 'unsupported'", font=dict(size=14)))
        fig.update_xaxes(title="Recall", range=[0, 1.02])
        fig.update_yaxes(title="Precision", range=[0, 1.05])
        fig.update_layout(legend=dict(orientation="v", y=0.02, yanchor="bottom", x=0.02, bgcolor="rgba(0,0,0,0.3)"))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with b:
        fi = list(rep["feature_importance"].items())[::-1]
        fig = go.Figure(go.Bar(x=[v for _, v in fi], y=[rep["feature_labels"][k] for k, _ in fi], orientation="h",
                               marker_color=C_BLUE, hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        plot_layout(fig, height=360, title=dict(text=f"Feature importance ({best})", font=dict(size=14)))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    st.markdown("#### Threshold explorer")
    models = list(rep["test_probs"])
    c1, c2 = st.columns([1, 2])
    mname = c1.selectbox("Model", models, index=models.index(best))
    default_thr = rep["models"][mname]["threshold"]
    thr = c2.slider("Decision threshold on P(unsupported)", 0.0, 1.0, float(round(default_thr, 2)), 0.01)
    y = np.array(rep["test_labels"])
    p = np.array(rep["test_probs"][mname])
    pred = (p >= thr).astype(int)
    tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    fn, tn = int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Precision", f"{prec:.2f}")
    m2.metric("Recall", f"{rec:.2f}")
    m3.metric("F1", f"{f1:.2f}")
    m4.metric("Missed bad citations (FN)", fn)
    a, b = st.columns([1, 1.4], gap="large")
    with a:
        cm = np.array([[tn, fp], [fn, tp]])
        fig = go.Figure(go.Heatmap(z=cm, x=["Pred. supported", "Pred. unsupported"], y=["True supported", "True unsupported"],
                                   text=cm, texttemplate="<b>%{text}</b>", textfont={"size": 18},
                                   colorscale=[[0, "#131a2b"], [1, "#2a5bd7"]], showscale=False, xgap=4, ygap=4))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(plot_layout(fig, height=300, title=dict(text="Confusion matrix", font=dict(size=14))),
                        width="stretch", config={"displayModeBar": False})
    with b:
        st.markdown(f"""<div class="card"><h4>Why false negatives cost more</h4>
A <b>false negative</b> means the detector certifies a citation that does not actually support its claim. The user
sees a green "Reliable" badge and stops checking — exactly the <i>right answer, wrong reason</i> failure we want to
catch. A <b>false positive</b> only costs a reader a few seconds to open the passage and confirm it.<br><br>
So training up-weights the <i>unsupported</i> class ×{rep['fn_weight']:.0f} on top of class balancing, and the decision
threshold is tuned on training-set out-of-fold predictions to reach recall ≥ {rep['target_recall']:.0%} on held-out
data, accepting lower precision.</div>""", unsafe_allow_html=True)
    with st.expander("Labeling rule (training only — uses QASPER gold evidence)"):
        st.markdown("A citation is **unsupported** if\n\n"
                    "1. the cited passage does **not** entail the claim **but** the gold evidence does, **or**\n"
                    "2. the cited passage is **not** gold evidence **and** the gold evidence does not entail the claim either.\n\n"
                    f"Otherwise it is **supported**. *Entails* = NLI entailment ≥ {config.NLI_THRESHOLD}. "
                    "At inference time the detector sees none of this — only the 16 features listed above.")


# ====================================================================== ablations tab
def render_ablations() -> None:
    abl = load_json(str(config.ABLATIONS_PATH))
    if not abl:
        st.info("No ablations yet. Run `python scripts/run_ablations.py`.")
        return
    s = load_json(str(config.EVAL_SUMMARY_PATH)) or {}
    note(s.get("n_questions"), abl["n_questions"])
    metrics = [("attribution_precision", "Attribution precision"), ("answer_f1", "Answer F1"),
               ("citation_coverage", "Citation coverage"), ("rawr_rate", "RAWR rate")]
    names = list(abl["ablations"])
    for i in range(0, len(names), 2):
        cols = st.columns(2, gap="large")
        for col, name in zip(cols, names[i:i + 2]):
            block = abl["ablations"][name]
            res = block["results"]
            mets = ([("precision_at_k", "Precision@k"), ("recall_at_k", "Recall@k")] if name == "Retrieval mode" else []) + metrics
            fig = go.Figure()
            for j, r in enumerate(res):
                fig.add_bar(name=r["setting"], x=[l for _, l in mets], y=[r[k] or 0 for k, _ in mets],
                            marker_color=[C_BLUE, C_ORANGE, C_AQUA, C_YELLOW][j % 4],
                            hovertemplate=r["setting"] + " · %{x}: %{y:.2f}<extra></extra>")
            plot_layout(fig, height=330, barmode="group", title=dict(text=name, font=dict(size=15)), bargap=0.25)
            fig.update_yaxes(range=[0, 1.05])
            with col:
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
                st.markdown(f'<div class="card" style="padding:10px 14px">💡 {esc(block["takeaway"])}</div>',
                            unsafe_allow_html=True)
    with st.expander("Full ablation table"):
        st.dataframe(pd.DataFrame([{"Ablation": n, **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}}
                                   for n, b in abl["ablations"].items() for r in b["results"]]),
                     hide_index=True, width="stretch")


# ====================================================================== about tab
def render_about() -> None:
    s = load_json(str(config.EVAL_SUMMARY_PATH))
    rep = load_json(str(config.DETECTOR_REPORT_PATH))
    abl = load_json(str(config.ABLATIONS_PATH))
    st.markdown("""<div class="card"><h4>Problem statement</h4>
RAG systems attach citations to their claims, but almost nobody checks whether the cited passage actually
<b>supports</b> the claim. An answer can be right or wrong along three independent dimensions —
<b>answer</b>, <b>retrieval</b> and <b>attribution</b> correctness. The most harmful failure is
<b>"right answer, wrong reason"</b>: the answer is correct but its citation doesn't support it, so it <i>looks</i>
verified. Checking citations normally needs ground-truth annotations, which do not exist at inference time.
</div>""", unsafe_allow_html=True)
    objectives = [
        ("RAG QA over full-text papers with a passage-level citation for every claim", True),
        ("Evaluation harness measuring answer, retrieval and attribution correctness independently (QASPER gold evidence)", bool(s)),
        ("Quantify & characterise 'right answer, wrong reason' (answer type, question length, section, retrieval, # claims)", bool(s)),
        ("Attribution Failure Detector using inference-time signals only, evaluated on held-out papers", bool(rep)),
        ("Interactive demo with attribution confidence and detector reliability per claim", True),
        ("Ablations: retrieval mode, k, α, chunking, NLI threshold, prompt", bool(abl)),
    ]
    st.markdown('<div class="card"><h4>Objectives</h4>' + "".join(
        f'<div style="padding:3px 0">{"✅" if ok else "⏳"} {esc(t)}</div>' for t, ok in objectives) + "</div>",
        unsafe_allow_html=True)
    arch = config.REPORT_DIR / "fig_architecture.png"
    if arch.exists():
        st.image(str(arch), caption="System architecture", width="stretch")
    a, b = st.columns(2, gap="large")
    a.markdown(f"""<div class="card"><h4>Dataset — QASPER (Dasigi et al., 2021)</h4>
5,049 information-seeking questions over 1,585 NLP papers, written by NLP practitioners who read only the title and
abstract, and answered by experts who also marked the <b>evidence paragraphs</b>. Answers are extractive,
abstractive, yes/no or unanswerable. We use {config.N_PAPERS} test-split papers that contain both answerable and
unanswerable questions and a stratified sample of {config.N_EVAL} questions (~20% unanswerable).</div>""",
               unsafe_allow_html=True)
    from src.llm import _provider
    provider, model = _provider()
    b.markdown(f"""<div class="card"><h4>Tech stack</h4>
• Retrieval: rank_bm25 + sentence-transformers <code>{config.EMBED_MODEL}</code> + FAISS (hybrid, min-max fused)<br>
• Generation: {provider.title()} <code>{model}</code> (pluggable Groq/Gemini), citation-constrained prompt, disk-cached<br>
• Verification: <code>{config.NLI_MODEL}</code> cross-encoder<br>
• Detector: scikit-learn (Logistic Regression, Random Forest, Gradient Boosting)<br>
• PDF parsing: PyMuPDF + font-size/numbering heading heuristics<br>
• UI: Streamlit + Plotly · Report figures: Matplotlib</div>""", unsafe_allow_html=True)
    st.markdown("""<div class="card"><h4>References</h4>
1. Lewis et al. (2020). <i>Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.</i> NeurIPS.<br>
2. Rashkin et al. (2023). <i>Measuring Attribution in Natural Language Generation Models</i> (AIS). Computational Linguistics.<br>
3. Bohnet et al. (2022). <i>Attributed Question Answering: Evaluation and Modeling for Attributed Large Language Models.</i> arXiv:2212.08037.<br>
4. Gao et al. (2023). <i>Enabling Large Language Models to Generate Text with Citations</i> (ALCE). EMNLP.<br>
5. Liu, Zhang &amp; Liang (2023). <i>Evaluating Verifiability in Generative Search Engines.</i> Findings of EMNLP.<br>
6. Huang et al. (2025). <i>A Survey on Hallucination in Large Language Models: Principles, Taxonomy, Challenges, and Open Questions.</i> ACM TOIS.<br>
7. Dasigi et al. (2021). <i>A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers</i> (QASPER). NAACL.
</div>""", unsafe_allow_html=True)


# ====================================================================== main
def main() -> None:
    st.markdown(f"<style>{load_css()}</style>", unsafe_allow_html=True)
    st.markdown("""<div class="hero"><h1>Attribution-Aware RAG for Scientific QA</h1>
<p>Every claim carries a passage-level citation, every citation is checked with NLI, and a learned detector flags
citations that look verified but aren't — the <b>right answer, wrong reason</b> failure.</p>
<div class="tagrow"><span class="tag">QASPER</span><span class="tag">Hybrid BM25 + dense</span>
<span class="tag">DeBERTa NLI</span><span class="tag">Attribution failure detector</span></div></div>""",
                unsafe_allow_html=True)
    try:
        opts = sidebar()
    except Exception:  # noqa: BLE001
        st.error("Could not load the paper library. Run `python scripts/build_index.py` first.")
        return
    tabs = st.tabs(["💬 Ask", "📊 Evaluation", "🛡 Detector", "🧪 Ablations", "ℹ️ About"])
    with tabs[0]:
        friendly(render_ask, opts)
    with tabs[1]:
        friendly(render_eval)
    with tabs[2]:
        friendly(render_detector)
    with tabs[3]:
        friendly(render_ablations)
    with tabs[4]:
        friendly(render_about)


main()
