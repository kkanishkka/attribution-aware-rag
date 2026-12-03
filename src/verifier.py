"""NLI verification of claim-citation pairs with cross-encoder/nli-deberta-v3-base.

premise = cited passage, hypothesis = claim (tags stripped).
NLI models trained on SNLI/MNLI degrade on long multi-sentence premises, so a passage is scored as
max entailment over windows (the full passage, each sentence, and each pair of adjacent sentences),
as in SummaC (Laban et al., 2022). The label order is read from the model config (id2label).
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

import config

_MEMO: dict[tuple[str, str], dict] = {}


@lru_cache(maxsize=1)
def get_nli():
    """Load the NLI cross-encoder once and resolve its label order."""
    from sentence_transformers import CrossEncoder
    model = CrossEncoder(config.NLI_MODEL, device=config.DEVICE, max_length=512)
    id2label = {int(k): v.lower() for k, v in model.model.config.id2label.items()}
    order = [id2label[i] for i in range(len(id2label))]
    assert set(order) == {"entailment", "neutral", "contradiction"}, order
    return model, order


def nli_probs(pairs: list[tuple[str, str]]) -> list[dict]:
    """Entailment / neutral / contradiction probabilities for (premise, hypothesis) pairs."""
    todo = [p for p in dict.fromkeys(pairs) if p not in _MEMO]
    if todo:
        model, order = get_nli()
        logits = np.asarray(model.predict(todo, batch_size=16, show_progress_bar=False,
                                          apply_softmax=False))
        logits = logits.reshape(len(todo), -1)
        probs = np.exp(logits - logits.max(1, keepdims=True))
        probs /= probs.sum(1, keepdims=True)
        for pair, row in zip(todo, probs):
            _MEMO[pair] = {lab: float(v) for lab, v in zip(order, row)}
    return [_MEMO[p] for p in pairs]


def passage_windows(text: str) -> list[str]:
    """Full passage + single sentences + adjacent sentence pairs."""
    sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", text) if x.strip()]
    wins = [text] + (sents if len(sents) > 1 else []) + [" ".join(sents[i:i + 2]) for i in range(len(sents) - 2)]
    return list(dict.fromkeys(wins))


def entail_passages(pairs: list[tuple[str, str]]) -> list[dict]:
    """For each (passage, claim): probabilities of the passage window that best entails the claim,
    plus that window's text under key "window"."""
    wins = [passage_windows(p) for p, _ in pairs]
    flat = nli_probs([(w, h) for ws, (_, h) in zip(wins, pairs) for w in ws])
    out, i = [], 0
    for ws in wins:
        scored = list(zip(ws, flat[i:i + len(ws)]))
        i += len(ws)
        best_w, best_p = max(scored, key=lambda t: t[1]["entailment"])
        out.append({**best_p, "window": best_w})
    return out


def verdict(probs: dict, threshold: float = config.NLI_THRESHOLD) -> str:
    """supported (entailment >= threshold) / contradicted / neutral."""
    if probs["entailment"] >= threshold:
        return "supported"
    if probs["contradiction"] > probs["neutral"] and probs["contradiction"] > probs["entailment"]:
        return "contradicted"
    return "neutral"


def verify_claims(claims: list[dict], passages: list[dict], threshold: float = config.NLI_THRESHOLD) -> list[dict]:
    """Attach NLI results to each claim.

    For every claim we score it against ALL retrieved passages (needed for detector features);
    the claim's verdict uses its cited passages, taking the max entailment for multi-cite claims.
    """
    by_pid = {p["pid"]: p for p in passages}
    pairs = [(p["text"], c["text"]) for c in claims for p in passages]
    flat = entail_passages(pairs) if pairs else []
    it = iter(flat)
    for c in claims:
        c["nli_all"] = {p["pid"]: next(it) for p in passages}
        cited = [pid for pid in c["cited"] if pid in by_pid]
        if cited:
            best_pid = max(cited, key=lambda pid: c["nli_all"][pid]["entailment"])
            c["nli"] = {k: v for k, v in c["nli_all"][best_pid].items() if k != "window"} | {"pid": best_pid}
            c["verdict"] = verdict(c["nli"], threshold)
        else:
            c["nli"] = {"entailment": 0.0, "neutral": 1.0, "contradiction": 0.0, "pid": None}
            c["verdict"] = "uncited"
        c["supported"] = c["verdict"] == "supported"
    return claims


def apply_threshold(claims: list[dict], threshold: float) -> None:
    """Re-label claims for a new NLI threshold without re-running the model."""
    for c in claims:
        if c.get("nli", {}).get("pid"):
            c["verdict"] = verdict(c["nli"], threshold)
        c["supported"] = c.get("verdict") == "supported"
