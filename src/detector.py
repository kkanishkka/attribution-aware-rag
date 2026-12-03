"""Attribution Failure Detector: train / evaluate / load / score.

Labels (training only, uses gold evidence) — a citation is UNSUPPORTED (1) if
  (a) the cited passage does not entail the claim but the gold evidence does, or
  (b) the cited passage is not gold evidence and the gold evidence does not entail the claim either.
Otherwise it is SUPPORTED (0). "Entails" means NLI entailment >= NLI_THRESHOLD.
"""
from __future__ import annotations

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from src.features import FEATURES, FEATURE_LABELS, citation_features


# ---------------------------------------------------------------- labels
def label_citation(cited_is_gold: bool, cited_entail: float, gold_entail: float,
                   thr: float = config.NLI_THRESHOLD) -> int:
    """1 = unsupported citation, 0 = supported (see module docstring)."""
    rule_a = cited_entail < thr and gold_entail >= thr
    rule_b = (not cited_is_gold) and gold_entail < thr
    return int(rule_a or rule_b)


# ---------------------------------------------------------------- models
def _class_weight(y: np.ndarray) -> dict:
    """Balanced weights, with the 'unsupported' class up-weighted to penalise false negatives."""
    n, n_pos = len(y), max(int(y.sum()), 1)
    n_neg = max(n - n_pos, 1)
    return {0: n / (2 * n_neg), 1: n / (2 * n_pos) * config.DETECTOR_FN_WEIGHT}


def make_models(y: np.ndarray) -> dict:
    cw = _class_weight(y)
    models = {
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(
            class_weight=cw, max_iter=2000, C=0.5, random_state=config.SEED)),
        "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=3,
                                               class_weight=cw, random_state=config.SEED, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05,
                                                       subsample=0.8, random_state=config.SEED),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                                          colsample_bytree=0.8, scale_pos_weight=cw[1] / cw[0],
                                          random_state=config.SEED, n_jobs=2, eval_metric="logloss")
    except Exception:  # noqa: BLE001 - xgboost is optional
        pass
    return models


def _fit(model, X, y):
    """Fit, passing sample weights to models without class_weight support."""
    m = clone(model)
    name = type(m).__name__
    if name == "GradientBoostingClassifier":
        cw = _class_weight(y)
        m.fit(X, y, sample_weight=np.where(y == 1, cw[1], cw[0]))
    else:
        m.fit(X, y)
    return m


def _metrics(y, prob, thr) -> dict:
    pred = (prob >= thr).astype(int)
    return {
        "threshold": float(thr),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y, prob)) if y.sum() else float("nan"),
        "roc_auc": float(roc_auc_score(y, prob)) if 0 < y.sum() < len(y) else float("nan"),
        "confusion": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def tune_threshold(y, prob, target_recall: float = config.DETECTOR_TARGET_RECALL) -> float:
    """Highest threshold whose recall on 'unsupported' is >= target (keeps precision as high as possible)."""
    prec, rec, thr = precision_recall_curve(y, prob)
    ok = [t for r, t in zip(rec[:-1], thr) if r >= target_recall]
    return float(max(ok)) if ok else 0.5


def _oof_probs(model, X, y, groups, n_splits: int = 3) -> np.ndarray:
    """Out-of-fold probabilities on the training split (used to tune the threshold without the test set)."""
    oof = np.zeros(len(y))
    n_splits = min(n_splits, len(np.unique(groups)))
    for tr, va in GroupKFold(n_splits=n_splits).split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            oof[va] = y[tr].mean()
            continue
        oof[va] = _fit(model, X[tr], y[tr]).predict_proba(X[va])[:, 1]
    return oof


def train_and_evaluate(df: pd.DataFrame) -> tuple[dict, dict]:
    """Paper-wise 70/30 split, compare baseline vs ML models, 5-fold grouped CV. Returns (report, bundle)."""
    X, y, groups = df[FEATURES].to_numpy(float), df["label"].to_numpy(int), df["paper_id"].to_numpy()
    split = GroupShuffleSplit(n_splits=1, test_size=config.DETECTOR_TEST_SIZE, random_state=config.SEED)
    tr, te = next(split.split(X, y, groups))
    train_papers, test_papers = sorted(set(groups[tr])), sorted(set(groups[te]))
    assert not set(train_papers) & set(test_papers), "paper leakage between train and test"

    report = {
        "n_labeled": int(len(y)), "n_unsupported": int(y.sum()), "n_supported": int(len(y) - y.sum()),
        "n_train": int(len(tr)), "n_test": int(len(te)), "train_papers": train_papers, "test_papers": test_papers,
        "label_rule": __doc__.split("Labels")[1].strip(), "features": FEATURES,
        "feature_labels": FEATURE_LABELS, "fn_weight": config.DETECTOR_FN_WEIGHT,
        "target_recall": config.DETECTOR_TARGET_RECALL, "models": {}, "cv": {}, "pr_curves": {},
        "warnings": [],
    }
    if len(y) < 100:
        report["warnings"].append(f"Only {len(y)} labeled citations (<100). Consider raising N_EVAL.")

    # Baseline: flag when NLI entailment is below the global threshold. Score = 1 - entailment.
    base_prob = 1 - df["nli_entail"].to_numpy(float)
    report["models"]["NLI threshold (baseline)"] = _metrics(y[te], base_prob[te], 1 - config.NLI_THRESHOLD)
    p, r, _ = precision_recall_curve(y[te], base_prob[te])
    report["pr_curves"]["NLI threshold (baseline)"] = {"precision": p.tolist(), "recall": r.tolist()}

    # Same baseline, but with its threshold tuned on the training papers exactly like the ML models
    TUNED = "NLI baseline (tuned τ)"
    base_thr = tune_threshold(y[tr], base_prob[tr])
    report["models"][TUNED] = _metrics(y[te], base_prob[te], base_thr)

    # Grouped 5-fold CV over all papers (small data -> report mean ± std)
    gkf = GroupKFold(n_splits=min(config.DETECTOR_CV_FOLDS, len(np.unique(groups))))
    cv_rows: dict[str, list] = {"NLI threshold (baseline)": [], TUNED: []}
    for ftr, fte in gkf.split(X, y, groups):
        cv_rows["NLI threshold (baseline)"].append(_cv_scores(y[fte], base_prob[fte], 1 - config.NLI_THRESHOLD))
        cv_rows[TUNED].append(_cv_scores(y[fte], base_prob[fte], tune_threshold(y[ftr], base_prob[ftr])))

    fitted, test_probs = {}, {}
    for name, model in make_models(y[tr]).items():
        m = _fit(model, X[tr], y[tr])
        thr = tune_threshold(y[tr], _oof_probs(model, X[tr], y[tr], groups[tr]))
        prob = m.predict_proba(X[te])[:, 1]
        report["models"][name] = _metrics(y[te], prob, thr)
        p, r, _ = precision_recall_curve(y[te], prob)
        report["pr_curves"][name] = {"precision": p.tolist(), "recall": r.tolist()}
        fitted[name], test_probs[name] = (m, thr), prob
        cv_rows[name] = []
        for ftr, fte in gkf.split(X, y, groups):
            if len(np.unique(y[ftr])) < 2:
                continue
            fm = _fit(model, X[ftr], y[ftr])
            cv_rows[name].append(_cv_scores(y[fte], fm.predict_proba(X[fte])[:, 1], 0.5))

    for name, rows in cv_rows.items():
        cdf = pd.DataFrame(rows)
        report["cv"][name] = {c: {"mean": float(cdf[c].mean()), "std": float(cdf[c].std(ddof=0))} for c in cdf}

    # Best ML model: highest mean CV PR-AUC (more stable than a single small test split)
    best = max(fitted, key=lambda n: report["cv"][n]["pr_auc"]["mean"])
    model, thr = fitted[best]
    report["best_model"] = best
    report["test_labels"] = y[te].tolist()
    report["test_probs"] = {n: test_probs[n].tolist() for n in test_probs}
    report["test_probs"]["NLI threshold (baseline)"] = base_prob[te].tolist()
    report["baseline_tuned_threshold"] = base_thr
    report["feature_importance"] = feature_importance(model)

    bundle = {"name": best, "model": model, "threshold": thr, "features": FEATURES,
              "medians": df.iloc[tr][FEATURES].median().to_dict()}
    return report, bundle


def _cv_scores(y, prob, thr) -> dict:
    pred = (prob >= thr).astype(int)
    return {
        "pr_auc": average_precision_score(y, prob) if y.sum() else np.nan,
        "roc_auc": roc_auc_score(y, prob) if 0 < y.sum() < len(y) else np.nan,
        "f1": f1_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
    }


def feature_importance(model) -> dict:
    """Native importance: |standardised coefficient| for LR, impurity/gain importance for trees."""
    est = model[-1] if hasattr(model, "steps") else model
    if hasattr(est, "coef_"):
        vals = np.abs(est.coef_[0])
    else:
        vals = np.asarray(est.feature_importances_, dtype=float)
    vals = vals / (vals.sum() or 1)
    return dict(sorted(zip(FEATURES, map(float, vals)), key=lambda kv: -kv[1]))


# ---------------------------------------------------------------- inference
@lru_cache(maxsize=1)
def load_detector() -> dict | None:
    if not config.DETECTOR_PATH.exists():
        return None
    return joblib.load(config.DETECTOR_PATH)


def _explain(bundle: dict, row: pd.DataFrame, prob: float) -> list[dict]:
    """Occlusion explanation: how much P(unsupported) moves when a feature is reset to its training median."""
    variants = pd.concat([row] * len(FEATURES), ignore_index=True)
    for i, f in enumerate(FEATURES):
        variants.loc[i, f] = bundle["medians"][f]
    probs = bundle["model"].predict_proba(variants[FEATURES].to_numpy(float))[:, 1]
    out = [{"feature": f, "label": FEATURE_LABELS[f], "value": float(row.iloc[0][f]),
            "effect": float(prob - p)} for f, p in zip(FEATURES, probs)]
    return sorted(out, key=lambda d: -abs(d["effect"]))[:3]


def score_result(result: dict) -> None:
    """Attach detector_prob / flagged / top_features to every claim (in place)."""
    bundle = load_detector()
    result["detector_name"] = bundle["name"] if bundle else "NLI baseline"
    result["detector_threshold"] = bundle["threshold"] if bundle else 1 - config.NLI_THRESHOLD
    for c in result.get("claims", []):
        c["citation_scores"] = {}
        if c["uncited"]:
            c.update(detector_prob=1.0, flagged=True, top_features=[])
            continue
        best = None
        for pid in c["cited"]:
            f = citation_features(c, pid, result["retrieved"], result.get("gen_confidence"))
            if bundle:
                row = pd.DataFrame([f])[FEATURES]
                prob = float(bundle["model"].predict_proba(row.to_numpy(float))[:, 1][0])
            else:
                prob = 1 - f["nli_entail"]
            c["citation_scores"][pid] = {"prob": prob, "features": f}
            if best is None or prob < best[1]:
                best = (pid, prob, f)
        pid, prob, f = best
        c["detector_prob"] = prob
        c["flagged"] = prob >= result["detector_threshold"]
        c["detector_pid"] = pid
        c["top_features"] = _explain(bundle, pd.DataFrame([f])[FEATURES], prob) if bundle else [
            {"feature": "nli_entail", "label": FEATURE_LABELS["nli_entail"], "value": f["nli_entail"],
             "effect": -f["nli_entail"]}]


def save(bundle: dict) -> None:
    joblib.dump(bundle, config.DETECTOR_PATH)
    load_detector.cache_clear()
