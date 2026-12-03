"""Ablations on N_ABLATION questions (reusing the LLM cache) -> data/results/ablations.json.

Retrieval mode, k, alpha, chunking, prompt strictness, and NLI threshold (NLI-only, no new LLM calls).
Usage:  python scripts/run_ablations.py
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from scripts.run_eval import run  # noqa: E402
from src.data_loader import get_questions  # noqa: E402
from src.evaluator import attribution_metrics, summarize  # noqa: E402
from src.pipeline import Settings  # noqa: E402
from src.verifier import apply_threshold  # noqa: E402

BASE = dict(k=config.TOP_K, mode="hybrid", alpha=config.ALPHA, strategy="paragraph", strict_prompt=True)

ABLATIONS = {
    "Retrieval mode": [("BM25", {"mode": "bm25"}), ("Dense", {"mode": "dense"}), ("Hybrid", {"mode": "hybrid"})],
    "Top-k": [("k=3", {"k": 3}), ("k=5", {"k": 5}), ("k=8", {"k": 8})],
    "Hybrid alpha": [("α=0.2", {"alpha": 0.2}), ("α=0.5", {"alpha": 0.5}), ("α=0.8", {"alpha": 0.8})],
    "Chunking": [("Paragraph", {"strategy": "paragraph"}), ("Fixed 200-token", {"strategy": "fixed"}),
                 ("Section-merged", {"strategy": "section"})],
    "Prompt": [("Strict citation prompt", {"strict_prompt": True}), ("No citation instruction", {"strict_prompt": False})],
}
NLI_THRESHOLDS = [0.3, 0.5, 0.7]


def settings_for(over: dict) -> Settings:
    p = {**BASE, **over}
    return Settings(k=p["k"], mode=p["mode"], alpha=p["alpha"], strategy=p["strategy"],
                    strict_prompt=p["strict_prompt"], with_confidence=False, use_detector=False)


def rows_path(s: Settings) -> Path:
    name = f"{s.mode}_k{s.k}_a{s.alpha}_{s.strategy}_{'strict' if s.strict_prompt else 'loose'}.jsonl"
    return config.ABLATION_ROWS_DIR / name


def metrics_of(rows: list[dict]) -> dict:
    s = summarize(rows)
    return {
        "precision_at_k": s["retrieval"]["precision_at_k"], "recall_at_k": s["retrieval"]["recall_at_k"],
        "answer_f1": s["answer"]["f1"], "answer_accuracy": s["answer"]["accuracy"],
        "attribution_precision": s["attribution"]["attribution_precision"],
        "citation_coverage": s["attribution"]["citation_coverage"],
        "all_supported_rate": s["attribution"]["all_claims_supported_rate"],
        "rawr_rate": s["rawr"]["rate_of_answered"], "rawr_count": s["rawr"]["count"],
        "abstention_recall": s["abstention"]["recall"], "n": s["n_questions"], "n_answered": s["n_answered"],
    }


def takeaway(name: str, results: list[dict]) -> str:
    def best(key, low=False):
        ok = [r for r in results if r[key] is not None]
        return (min if low else max)(ok, key=lambda r: r[key]) if ok else None
    a, r, f = best("attribution_precision"), best("rawr_rate", low=True), best("answer_f1")
    if name == "NLI threshold":
        lo, hi = results[0], results[-1]
        return (f"Raising the threshold from {lo['setting']} to {hi['setting']} lowers measured attribution precision "
                f"{lo['attribution_precision']:.0%} → {hi['attribution_precision']:.0%} and raises the RAWR rate "
                f"{lo['rawr_rate']:.0%} → {hi['rawr_rate']:.0%}: the headline number is threshold-sensitive.")
    if name == "Prompt":
        s, l = results[0], results[1]
        return (f"Without the strict instruction, citation coverage drops {s['citation_coverage']:.0%} → "
                f"{l['citation_coverage']:.0%} and attribution precision {s['attribution_precision']:.0%} → "
                f"{l['attribution_precision']:.0%}.")
    return (f"Best attribution precision with {a['setting']} ({a['attribution_precision']:.0%}); best answer F1 with "
            f"{f['setting']} ({f['answer_f1']:.2f}); lowest RAWR rate with {r['setting']} ({r['rawr_rate']:.0%}).")


def main() -> None:
    questions = get_questions(config.N_ABLATION)
    out = {"n_questions": len(questions), "ablations": {}}
    for name, variants in ABLATIONS.items():
        print(f"\n### {name}")
        res = []
        for label, over in variants:
            s = settings_for(over)
            rows = run(questions, s, rows_path(s), verbose=False)
            if len(rows) < len(questions):
                print(f"  {label}: incomplete ({len(rows)}/{len(questions)}). Rerun to resume.")
            m = metrics_of(rows)
            res.append({"setting": label, **m})
            print(f"  {label:26s} P@k={m['precision_at_k']:.2f} R@k={m['recall_at_k']:.2f} F1={m['answer_f1']:.2f} "
                  f"attrP={m['attribution_precision']:.2f} cov={m['citation_coverage']:.2f} RAWR={m['rawr_rate']:.2f}")
        out["ablations"][name] = {"results": res, "takeaway": takeaway(name, res)}

    # NLI threshold: re-label the default configuration's claims, no new LLM or retrieval calls
    print("\n### NLI threshold")
    base_rows = run(questions, settings_for({}), rows_path(settings_for({})), verbose=False)
    res = []
    for thr in NLI_THRESHOLDS:
        rows = copy.deepcopy(base_rows)
        for r in rows:
            apply_threshold(r["result"]["claims"], thr)
            r.update(attribution_metrics(r["result"]))
        m = metrics_of(rows)
        res.append({"setting": f"τ={thr}", **m})
        print(f"  τ={thr}: attrP={m['attribution_precision']:.2f} RAWR={m['rawr_rate']:.2f}")
    out["ablations"]["NLI threshold"] = {"results": res, "takeaway": takeaway("NLI threshold", res)}

    config.ABLATIONS_PATH.write_text(json.dumps(out, indent=1))
    print(f"\nsaved {config.ABLATIONS_PATH}")
    for name, v in out["ablations"].items():
        print(f"- {name}: {v['takeaway']}")


if __name__ == "__main__":
    main()
