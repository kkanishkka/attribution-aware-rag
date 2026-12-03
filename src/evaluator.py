"""Metrics for the three correctness dimensions, the 2x2 matrix and failure characterisation."""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from src.text_utils import containment, exact_match, normalize_answer, section_category, token_f1
from src.verifier import entail_passages


# ---------------------------------------------------------------- gold evidence matching
def gold_pids(question: dict, passages: list[dict]) -> list[list[str]]:
    """For every annotation, the passages that contain its evidence (content-token containment >= 0.6)."""
    out = []
    for ev_list in question["gold_evidence"]:
        pids = []
        for ev in ev_list:
            for p in passages:
                if containment(ev, p["text"]) >= config.EVIDENCE_MATCH_OVERLAP and p["pid"] not in pids:
                    pids.append(p["pid"])
        out.append(pids)
    return out


def retrieval_metrics(retrieved: list[str], per_ann: list[list[str]]) -> dict:
    """precision@k vs. the union of gold passages; recall@k = max over annotators (as in QASPER evidence F1)."""
    union = {p for ann in per_ann for p in ann}
    if not union:
        return {"precision_at_k": None, "recall_at_k": None, "gold_retrieved": None}
    hit = [p for p in retrieved if p in union]
    recalls = [len(set(retrieved) & set(a)) / len(a) for a in per_ann if a]
    return {"precision_at_k": len(hit) / max(len(retrieved), 1), "recall_at_k": max(recalls),
            "gold_retrieved": bool(hit)}


# ---------------------------------------------------------------- answer correctness
def _yes_no(s: str) -> str | None:
    w = normalize_answer(s).split()
    return w[0] if w and w[0] in ("yes", "no") else None


def answer_metrics(result: dict, question: dict) -> dict:
    """Token-F1 / EM (SQuAD normalisation, max over gold answers). Abstention is scored as its own answer."""
    pred_un = result["unanswerable"]
    if question["all_unanswerable"]:
        return {"f1": float(pred_un), "em": float(pred_un), "correct": pred_un}
    if pred_un:
        return {"f1": 0.0, "em": 0.0, "correct": False}
    f1s, ems = [], []
    for g in question["gold_answers"]:
        if g in ("Yes", "No"):
            yn = _yes_no(result["short_answer"]) or _yes_no(result["answer_text"])
            f1s.append(float(yn == g.lower()))
            ems.append(float(yn == g.lower()))
        else:
            f1s.append(max(token_f1(result["short_answer"], g), token_f1(result["answer_text"], g)))
            ems.append(exact_match(result["short_answer"], g))
    f1 = max(f1s)
    return {"f1": f1, "em": max(ems), "correct": f1 >= config.ANSWER_F1_CORRECT}


# ---------------------------------------------------------------- attribution
def attribution_metrics(result: dict) -> dict:
    claims = result["claims"]
    if result["unanswerable"] or not claims:
        return {"n_claims": 0, "n_supported": 0, "n_cited": 0, "attribution_precision": None,
                "citation_coverage": None, "attribution_correct": None}
    n, sup, cited = len(claims), sum(c["supported"] for c in claims), sum(not c["uncited"] for c in claims)
    return {"n_claims": n, "n_supported": sup, "n_cited": cited, "attribution_precision": sup / n,
            "citation_coverage": cited / n, "attribution_correct": sup == n}


def gold_entailment(claims: list[dict], gold_passages: list[dict]) -> list[float]:
    """Max NLI entailment of each claim over the gold evidence passages (label construction only)."""
    if not gold_passages:
        return [0.0 for _ in claims]
    pairs = [(p["text"], c["text"]) for c in claims for p in gold_passages]
    probs = iter(entail_passages(pairs))
    return [max(next(probs)["entailment"] for _ in gold_passages) for _ in claims]


# ---------------------------------------------------------------- aggregation
def _mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def quadrant(row: dict) -> str | None:
    if row["all_unanswerable"] or row["unanswerable"] or row["attribution_correct"] is None:
        return None
    a, b = row["answer_correct"], row["attribution_correct"]
    return {(True, True): "Right answer, right reason", (True, False): "Right answer, wrong reason",
            (False, True): "Wrong answer, supported citations", (False, False): "Wrong answer, wrong reason"}[(a, b)]


def summarize(rows: list[dict]) -> dict:
    """Aggregate per-question rows into the headline metrics and the 2x2 matrix."""
    df = pd.DataFrame(rows)
    ans = df[~df.all_unanswerable]
    answered = ans[~ans.unanswerable & ans.attribution_correct.notna()]
    un = df[df.all_unanswerable]

    pred_un = df.unanswerable.astype(bool)
    tp = int((pred_un & df.all_unanswerable).sum())
    abst_p = tp / pred_un.sum() if pred_un.sum() else None
    abst_r = tp / len(un) if len(un) else None

    quads = answered.apply(quadrant, axis=1).value_counts().to_dict()
    matrix = [[quads.get("Right answer, right reason", 0), quads.get("Right answer, wrong reason", 0)],
              [quads.get("Wrong answer, supported citations", 0), quads.get("Wrong answer, wrong reason", 0)]]
    n_rawr, n_right = matrix[0][1], matrix[0][0] + matrix[0][1]
    return {
        "n_questions": len(df), "n_answerable": len(ans), "n_unanswerable": len(un), "n_answered": len(answered),
        "retrieval": {"precision_at_k": _mean(ans.precision_at_k), "recall_at_k": _mean(ans.recall_at_k),
                      "gold_retrieved_rate": _mean(ans.gold_retrieved.map(lambda v: None if v is None else float(v)))},
        "answer": {"f1": _mean(ans.f1), "em": _mean(ans.em), "accuracy": _mean(ans.answer_correct.astype(float)),
                   "f1_all": _mean(df.f1)},
        "attribution": {"attribution_precision": _mean(answered.attribution_precision),
                        "citation_coverage": _mean(answered.citation_coverage),
                        "all_claims_supported_rate": _mean(answered.attribution_correct.astype(float)),
                        "n_claims": int(answered.n_claims.sum()), "n_supported": int(answered.n_supported.sum())},
        "abstention": {"precision": abst_p, "recall": abst_r, "n_abstained": int(pred_un.sum()),
                       "false_abstentions": int((pred_un & ~df.all_unanswerable).sum())},
        "matrix": {"rows": ["Answer correct", "Answer wrong"], "cols": ["Attribution correct", "Attribution wrong"],
                   "values": matrix},
        "rawr": {"count": n_rawr, "rate_of_answered": n_rawr / len(answered) if len(answered) else None,
                 "rate_of_correct": n_rawr / n_right if n_right else None, "n_correct": n_right},
        "characterization": characterize(answered),
    }


def _bucket_len(n: int) -> str:
    return "short (≤8 words)" if n <= 8 else "medium (9-12)" if n <= 12 else "long (>12)"


def characterize(answered: pd.DataFrame) -> dict:
    """RAWR rate broken down by several factors.

    rate = P(attribution wrong | answer correct) inside each bucket; n = # correct answers in the bucket.
    """
    correct = answered[answered.answer_correct].copy()
    if correct.empty:
        return {}
    correct["q_len"] = correct.question.str.split().str.len().map(_bucket_len)
    correct["n_claims_b"] = correct.n_claims.map(lambda n: "1 claim" if n == 1 else "2 claims" if n == 2 else "3+ claims")
    correct["gold_ret"] = correct.gold_retrieved.map({True: "gold retrieved", False: "gold missed"}).fillna("unknown")
    correct["rawr"] = ~correct.attribution_correct.astype(bool)
    out = {}
    for name, col in [("answer_type", "answer_type"), ("question_length", "q_len"),
                      ("cited_section", "cited_section"), ("gold_evidence_retrieved", "gold_ret"),
                      ("num_claims", "n_claims_b")]:
        g = correct.groupby(col)["rawr"].agg(["mean", "count", "sum"]).reset_index()
        if name == "question_length":
            g = g.sort_values(col, key=lambda c: c.map({"short (≤8 words)": 0, "medium (9-12)": 1, "long (>12)": 2}))
        out[name] = [{"bucket": str(r[col]), "rate": float(r["mean"]), "n": int(r["count"]), "rawr": int(r["sum"])}
                     for _, r in g.iterrows()]
    return out


def cited_section(result: dict) -> str:
    """Most frequently cited section category in an answer (for characterisation)."""
    by_pid = {p["pid"]: p for p in result["retrieved"]}
    secs = [section_category(by_pid[pid]["section"]) for c in result["claims"] for pid in c["cited"] if pid in by_pid]
    return max(set(secs), key=secs.count) if secs else "none"


def gold_check(result: dict, question: dict, passages: list[dict]) -> dict:
    """Gold-evidence comparison for one QASPER question (used by the demo UI)."""
    per_ann = gold_pids(question, passages)
    union = sorted({p for a in per_ann for p in a}, key=lambda x: int(x[1:]))
    retrieved = [p["pid"] for p in result["retrieved"]]
    by_pid = {p["pid"]: p for p in passages}
    am = answer_metrics(result, question)
    rm = retrieval_metrics(retrieved, per_ann) if not question["all_unanswerable"] else {}
    att = attribution_metrics(result)
    return {
        "gold_answers": question["gold_answers"], "answer_type": question["answer_type"],
        "all_unanswerable": question["all_unanswerable"],
        "gold_evidence": [{"pid": p, "section": by_pid[p]["section"], "text": by_pid[p]["text"],
                           "retrieved": p in retrieved} for p in union],
        "retrieved_is_gold": {pid: pid in union for pid in retrieved},
        "answer_f1": am["f1"], "answer_correct": bool(am["correct"]),
        "retrieval_correct": None if question["all_unanswerable"] else bool(rm.get("gold_retrieved")),
        "attribution_correct": att["attribution_correct"],
        "recall_at_k": rm.get("recall_at_k"),
    }
