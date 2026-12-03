"""Train and evaluate the Attribution Failure Detector -> models/detector.joblib + detector_report.json.

Usage:  python scripts/train_detector.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

import config  # noqa: E402
from scripts.run_eval import load_rows  # noqa: E402
from src import detector  # noqa: E402


def main() -> None:
    rows = load_rows(config.EVAL_ROWS_PATH)
    if not rows:
        sys.exit("No eval rows found. Run scripts/run_eval.py first.")
    df = pd.DataFrame([c for r in rows for c in r["citations"]])
    print(f"labeled citations: {len(df)} from {df.qid.nunique()} questions / {df.paper_id.nunique()} papers")
    print(f"  unsupported={int(df.label.sum())}  supported={int((1 - df.label).sum())}")
    if len(df) < 100:
        print(f"  WARNING: only {len(df)} labeled citations (<100). Consider raising N_EVAL in config.py.")
    if df.label.nunique() < 2:
        sys.exit("Only one label class present; cannot train a detector.")

    report, bundle = detector.train_and_evaluate(df)
    detector.save(bundle)
    config.DETECTOR_REPORT_PATH.write_text(json.dumps(report, indent=1))

    print(f"\npaper-wise split: {len(report['train_papers'])} train papers / {len(report['test_papers'])} test papers, "
          f"overlap = {len(set(report['train_papers']) & set(report['test_papers']))}")
    print(f"train citations={report['n_train']}  test citations={report['n_test']}\n")
    print(f"{'model':28s} {'thr':>5s} {'P':>6s} {'R':>6s} {'F1':>6s} {'PR-AUC':>7s} | CV PR-AUC (mean±std)")
    for name, m in report["models"].items():
        cv = report["cv"][name]["pr_auc"]
        print(f"{name:28s} {m['threshold']:5.2f} {m['precision']:6.3f} {m['recall']:6.3f} {m['f1']:6.3f} "
              f"{m['pr_auc']:7.3f} | {cv['mean']:.3f} ± {cv['std']:.3f}")
    print(f"\nbest model (by CV PR-AUC): {report['best_model']}  -> saved to {config.DETECTOR_PATH}")
    print("confusion [[TN, FP], [FN, TP]]:", report["models"][report["best_model"]]["confusion"])
    print("top features:", list(report["feature_importance"].items())[:5])


if __name__ == "__main__":
    main()
