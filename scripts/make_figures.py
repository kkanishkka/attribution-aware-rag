"""Report figures (PNG, 300 dpi) and result tables (Markdown + LaTeX) -> report_assets/.

Usage:  python scripts/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

import config  # noqa: E402

OUT = config.REPORT_DIR
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # validated categorical order
GOOD, WARN, CRIT = "#0ca30c", "#fab219", "#d03b3b"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUES = ["#f0f5fc", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "axes.titleweight": "bold", "axes.titlesize": 10.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False, "figure.dpi": 100,
})


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  wrote", f"{name}.png")


def write_table(df: pd.DataFrame, name: str, caption: str) -> None:
    (OUT / f"{name}.md").write_text(f"**{caption}**\n\n" + df.to_markdown(index=False) + "\n")
    latex = df.to_latex(index=False, escape=True, caption=caption, label=f"tab:{name}", position="h")
    (OUT / f"{name}.tex").write_text(latex)
    print("  wrote", f"{name}.md/.tex")


def pct(v) -> str:
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{100 * v:.1f}%"


def num(v, d=3) -> str:
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


# ---------------------------------------------------------------- architecture
def architecture() -> None:
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.set_xlim(0, 11); ax.set_ylim(0, 4.4); ax.axis("off"); ax.grid(False)
    w, h, gap = 1.8, 1.3, 0.35
    xs = [0.15 + i * (w + gap) for i in range(5)]
    top = [("Paper\n(QASPER / PDF)", "pymupdf + section\nheuristics, chunking"),
           ("Hybrid Retriever", "BM25 + bge-small/FAISS\nα·BM25 + (1-α)·cos"),
           ("LLM Generator", "citation-constrained\nprompt, [P#] per claim"),
           ("NLI Verifier", "DeBERTa-v3 cross-encoder\nentail / neutral / contra"),
           ("Failure Detector", "inference-time features\nLR / RF / GB")]
    boxes = [(x, 2.6, t, sub, SERIES[0]) for x, (t, sub) in zip(xs, top)]
    boxes += [(xs[3], 0.3, "Evaluation Harness", "answer · retrieval · attribution\n(QASPER gold evidence)", SERIES[1]),
              (xs[4], 0.3, "Streamlit Demo", "claim-level trust,\nflags & inspector", SERIES[2])]
    for x, y, title, sub, color in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc="white", ec=color, lw=1.6))
        ax.text(x + w / 2, y + 0.95, title, ha="center", va="center", fontsize=9.5, weight="bold", color=INK)
        ax.text(x + w / 2, y + 0.38, sub, ha="center", va="center", fontsize=7.4, color=MUTED)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, color=MUTED, lw=1.3))
    for x in xs[:-1]:
        arrow(x + w + 0.03, 2.6 + h / 2, x + w + gap - 0.03, 2.6 + h / 2)
    arrow(xs[3] + w / 2, 2.55, xs[3] + w / 2, 1.65)
    ax.text(xs[3] + w / 2 + 0.08, 2.1, "verified claims\n+ citations", ha="left", va="center", fontsize=7, color=MUTED)
    arrow(xs[4] + w / 2, 2.55, xs[4] + w / 2, 1.65)
    ax.text(xs[4] + w / 2 + 0.08, 2.1, "reliability\nscores", ha="left", va="center", fontsize=7, color=MUTED)
    ax.text(5.5, 4.25, "Attribution-Aware RAG for Scientific QA", ha="center", fontsize=12, weight="bold", color=INK)
    save(fig, "fig_architecture")


# ---------------------------------------------------------------- evaluation
def evaluation(summary: dict) -> None:
    m = np.array(summary["matrix"]["values"])
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.grid(False)
    ax.imshow(m, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", BLUES[:5]))
    labels = [["Right answer,\nright reason", "Right answer,\nWRONG REASON"],
              ["Wrong answer,\nsupported cites", "Wrong answer,\nwrong reason"]]
    tot = m.sum() or 1
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{labels[i][j]}\n{m[i, j]} ({m[i, j] / tot:.0%})", ha="center", va="center",
                    fontsize=9, color="white" if m[i, j] > m.max() * 0.55 else INK, weight="bold" if (i, j) == (0, 1) else None)
    ax.add_patch(plt.Rectangle((0.5, -0.5), 1, 1, fill=False, ec=CRIT, lw=3))
    ax.set_xticks([0, 1], ["Attribution correct", "Attribution wrong"])
    ax.set_yticks([0, 1], ["Answer correct", "Answer wrong"])
    ax.set_title(f"Answer × attribution correctness (n={tot} answered)")
    save(fig, "fig_2x2_matrix")

    ch = summary.get("characterization", {})
    names = {"answer_type": "Answer type", "question_length": "Question length", "cited_section": "Cited section",
             "gold_evidence_retrieved": "Gold evidence retrieved?", "num_claims": "# claims in answer"}
    keys = [k for k in names if ch.get(k)]
    if keys:
        fig, axes = plt.subplots(1, len(keys), figsize=(3.1 * len(keys), 3.4), sharey=True)
        for ax, k in zip(np.atleast_1d(axes), keys):
            d = ch[k]
            x = np.arange(len(d))
            ax.bar(x, [r["rate"] for r in d], color=SERIES[1], width=0.6)
            for xi, r in zip(x, d):
                ax.text(xi, r["rate"] + 0.02, f"{r['rate']:.0%}\nn={r['n']}", ha="center", fontsize=7, color=MUTED)
            ax.set_xticks(x, [r["bucket"] for r in d], rotation=35, ha="right", fontsize=7.5)
            ax.set_title(names[k], fontsize=9)
            ax.set_ylim(0, 1.15)
        np.atleast_1d(axes)[0].set_ylabel("P(attribution wrong | answer right)")
        save(fig, "fig_failure_characterization")
        for k in keys:
            write_table(pd.DataFrame([{"Bucket": r["bucket"], "Correct answers (n)": r["n"], "RAWR (n)": r["rawr"],
                                       "RAWR rate": pct(r["rate"])} for r in ch[k]]),
                        f"tab_char_{k}", f"Right-answer-wrong-reason rate by {names[k].lower()}")

    s = summary
    write_table(pd.DataFrame([
        ["Retrieval", "Precision@k", num(s["retrieval"]["precision_at_k"])],
        ["Retrieval", "Recall@k", num(s["retrieval"]["recall_at_k"])],
        ["Retrieval", "Gold evidence retrieved (any)", pct(s["retrieval"]["gold_retrieved_rate"])],
        ["Answer", "Token F1", num(s["answer"]["f1"])],
        ["Answer", "Exact match", num(s["answer"]["em"])],
        ["Answer", f"Accuracy (F1 ≥ {config.ANSWER_F1_CORRECT})", pct(s["answer"]["accuracy"])],
        ["Attribution", "Attribution precision (claims supported)", pct(s["attribution"]["attribution_precision"])],
        ["Attribution", "Citation coverage", pct(s["attribution"]["citation_coverage"])],
        ["Attribution", "Answers with all claims supported", pct(s["attribution"]["all_claims_supported_rate"])],
        ["Abstention", "Precision", num(s["abstention"]["precision"])],
        ["Abstention", "Recall", num(s["abstention"]["recall"])],
        ["Headline", "Right answer, wrong reason (of answered)", pct(s["rawr"]["rate_of_answered"])],
        ["Headline", "Right answer, wrong reason (of correct answers)", pct(s["rawr"]["rate_of_correct"])],
    ], columns=["Dimension", "Metric", "Value"]), "tab_main_results",
        f"Main results on {s['n_questions']} QASPER questions ({s['n_answerable']} answerable)")
    write_table(pd.DataFrame([["Answer correct", *m[0]], ["Answer wrong", *m[1]]],
                             columns=["", "Attribution correct", "Attribution wrong"]),
                "tab_2x2", "Answer correctness × attribution correctness (answered questions)")


# ---------------------------------------------------------------- ablations
ABL_METRICS = [("attribution_precision", "Attribution precision"), ("answer_f1", "Answer F1"),
               ("citation_coverage", "Citation coverage"), ("rawr_rate", "RAWR rate")]


def ablations(abl: dict) -> None:
    for name, block in abl["ablations"].items():
        res = block["results"]
        mets = [("precision_at_k", "Precision@k"), ("recall_at_k", "Recall@k")] if name == "Retrieval mode" else []
        mets = mets + ABL_METRICS
        fig, ax = plt.subplots(figsize=(7.2, 3.4))
        x = np.arange(len(mets))
        w = 0.8 / len(res)
        for i, r in enumerate(res):
            vals = [r[k] or 0 for k, _ in mets]
            ax.bar(x + (i - (len(res) - 1) / 2) * w, vals, w * 0.92, label=r["setting"], color=SERIES[i])
        ax.set_xticks(x, [lbl for _, lbl in mets], fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"Ablation: {name} (n={abl['n_questions']})")
        ax.legend(ncol=len(res), loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8)
        save(fig, "fig_ablation_" + name.lower().replace(" ", "_").replace("-", ""))
        df = pd.DataFrame([{"Setting": r["setting"], "P@k": num(r["precision_at_k"]), "R@k": num(r["recall_at_k"]),
                            "Answer F1": num(r["answer_f1"]), "Attr. precision": pct(r["attribution_precision"]),
                            "Coverage": pct(r["citation_coverage"]), "RAWR": pct(r["rawr_rate"])} for r in res])
        write_table(df, "tab_ablation_" + name.lower().replace(" ", "_").replace("-", ""), f"Ablation: {name}")

    rm = abl["ablations"].get("Retrieval mode")
    if rm:
        fig, ax = plt.subplots(figsize=(4.8, 3.2))
        x = np.arange(2)
        for i, r in enumerate(rm["results"]):
            ax.bar(x + (i - 1) * 0.26, [r["precision_at_k"], r["recall_at_k"]], 0.24, label=r["setting"], color=SERIES[i])
        ax.set_xticks(x, ["Precision@k", "Recall@k"])
        ax.set_ylim(0, 1)
        ax.set_title("Retrieval: BM25 vs dense vs hybrid")
        ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
        save(fig, "fig_retrieval_comparison")


# ---------------------------------------------------------------- detector
def detector(rep: dict) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    for i, (name, c) in enumerate(rep["pr_curves"].items()):
        ap = rep["models"][name]["pr_auc"]
        ax.plot(c["recall"], c["precision"], lw=2, color=SERIES[i % len(SERIES)],
                ls="--" if "baseline" in name else "-", label=f"{name} (AP={ap:.2f})")
    prev = np.mean(rep["test_labels"])
    ax.axhline(prev, color=MUTED, lw=1, ls=":", label=f"chance ({prev:.2f})")
    ax.set_xlabel("Recall (unsupported)"); ax.set_ylabel("Precision (unsupported)")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.05)
    ax.set_title("Detector precision-recall (held-out papers)")
    ax.legend(fontsize=7, loc="lower left")
    save(fig, "fig_detector_pr_curve")

    best = rep["best_model"]
    cm = np.array(rep["models"][best]["confusion"])
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.grid(False)
    ax.imshow(cm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", BLUES[:5]))
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=13, weight="bold",
                    color="white" if cm[i, j] > cm.max() * 0.55 else INK)
    ax.set_xticks([0, 1], ["Pred. supported", "Pred. unsupported"])
    ax.set_yticks([0, 1], ["True supported", "True unsupported"])
    ax.set_title(f"{best} @ τ={rep['models'][best]['threshold']:.2f}")
    save(fig, "fig_detector_confusion")

    fi = list(rep["feature_importance"].items())[::-1]
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.barh([rep["feature_labels"][k] for k, _ in fi], [v for _, v in fi], color=SERIES[0], height=0.6)
    ax.set_xlabel("Normalised importance")
    ax.set_title(f"Feature importance ({best})")
    save(fig, "fig_detector_feature_importance")

    rows = []
    for name, m in rep["models"].items():
        cv = rep["cv"].get(name, {})
        f = lambda k: f"{cv[k]['mean']:.3f} ± {cv[k]['std']:.3f}" if k in cv else "–"  # noqa: E731
        rows.append({"Model": name, "Threshold": num(m["threshold"], 2), "Precision": num(m["precision"]),
                     "Recall": num(m["recall"]), "F1": num(m["f1"]), "PR-AUC": num(m["pr_auc"]),
                     "CV PR-AUC": f("pr_auc"), "CV F1": f("f1")})
    write_table(pd.DataFrame(rows), "tab_detector",
                f"Attribution failure detector on held-out papers ({rep['n_test']} citations); "
                f"5-fold grouped CV over {rep['n_labeled']} citations")


def main() -> None:
    print("Writing report assets to", OUT)
    architecture()
    if config.EVAL_SUMMARY_PATH.exists():
        evaluation(json.loads(config.EVAL_SUMMARY_PATH.read_text()))
    if config.ABLATIONS_PATH.exists():
        ablations(json.loads(config.ABLATIONS_PATH.read_text()))
    if config.DETECTOR_REPORT_PATH.exists():
        detector(json.loads(config.DETECTOR_REPORT_PATH.read_text()))


if __name__ == "__main__":
    main()
