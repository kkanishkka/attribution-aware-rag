"""Inference-time features for the Attribution Failure Detector.

One row per (claim, cited passage) pair. Nothing here touches gold annotations, so the same
function is used for training and live inference.
"""
from __future__ import annotations

from src.text_utils import jaccard, rouge_l

FEATURES = [
    "nli_entail", "nli_neutral", "nli_contra",
    "hybrid_score", "bm25_score", "dense_score",
    "rank", "is_top1", "score_gap",
    "jaccard", "rouge_l",
    "claim_len", "n_citations", "gen_confidence",
    "best_alt_entail", "entail_margin",
]

FEATURE_LABELS = {
    "nli_entail": "NLI entailment", "nli_neutral": "NLI neutral", "nli_contra": "NLI contradiction",
    "hybrid_score": "Hybrid score", "bm25_score": "BM25 score", "dense_score": "Dense score",
    "rank": "Retrieval rank", "is_top1": "Is top-1 passage", "score_gap": "Score gap to top-1",
    "jaccard": "Lexical Jaccard", "rouge_l": "ROUGE-L overlap", "claim_len": "Claim length",
    "n_citations": "# citations", "gen_confidence": "Generation confidence",
    "best_alt_entail": "Best entailment by another passage", "entail_margin": "Entailment margin vs. others",
}


def citation_features(claim: dict, pid: str, passages: list[dict], gen_confidence: float | None) -> dict:
    """Feature dict for one claim-citation pair."""
    by_pid = {p["pid"]: p for p in passages}
    p = by_pid[pid]
    top = max(passages, key=lambda x: x["hybrid"])
    nli = claim["nli_all"][pid]
    others = [v["entailment"] for k, v in claim["nli_all"].items() if k != pid]
    best_alt = max(others) if others else 0.0
    return {
        "nli_entail": nli["entailment"], "nli_neutral": nli["neutral"], "nli_contra": nli["contradiction"],
        "hybrid_score": p["hybrid"], "bm25_score": p["bm25"], "dense_score": p["dense"],
        "rank": p["rank"], "is_top1": float(p["rank"] == 1), "score_gap": top["hybrid"] - p["hybrid"],
        "jaccard": jaccard(claim["text"], p["text"]), "rouge_l": rouge_l(claim["text"], p["text"]),
        "claim_len": len(claim["text"].split()), "n_citations": len(claim["cited"]),
        "gen_confidence": 0.5 if gen_confidence is None else gen_confidence,
        "best_alt_entail": best_alt, "entail_margin": nli["entailment"] - best_alt,
    }


def answer_features(result: dict) -> list[dict]:
    """Feature rows for every claim-citation pair in a pipeline result (with ids for joining)."""
    rows = []
    for c in result.get("claims", []):
        for pid in c["cited"]:
            f = citation_features(c, pid, result["retrieved"], result.get("gen_confidence"))
            rows.append({"claim_idx": c["idx"], "pid": pid, **f})
    return rows
