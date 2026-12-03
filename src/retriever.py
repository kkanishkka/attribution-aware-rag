"""Sparse (BM25), dense (bge + FAISS) and hybrid retrieval over a single paper."""
from __future__ import annotations

import numpy as np

import config
from src.indexer import PaperIndex, build_index, embed_query
from src.text_utils import bm25_tokenize


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return np.zeros_like(x) if hi - lo < 1e-9 else (x - lo) / (hi - lo)


def score_all(query: str, idx: PaperIndex) -> dict[str, np.ndarray]:
    """BM25 and cosine scores for every passage of the paper."""
    bm25 = np.asarray(idx.bm25.get_scores(bm25_tokenize(query) or ["_"]), dtype="float32")
    n = len(idx.passages)
    sims, ids = idx.faiss_index.search(embed_query(query), n)
    dense = np.zeros(n, dtype="float32")
    dense[ids[0]] = sims[0]
    return {"bm25": bm25, "dense": dense}


def retrieve(query: str, paper: dict, k: int = config.TOP_K, mode: str = "hybrid",
             alpha: float = config.ALPHA, strategy: str = "paragraph") -> list[dict]:
    """Top-k passages with all three scores and the rank under `mode`.

    hybrid = alpha * minmax(BM25) + (1 - alpha) * minmax(cosine)
    """
    idx = build_index(paper, strategy)
    s = score_all(query, idx)
    hybrid = alpha * _minmax(s["bm25"]) + (1 - alpha) * _minmax(s["dense"])
    rank_by = {"bm25": s["bm25"], "dense": s["dense"], "hybrid": hybrid}[mode]
    order = np.argsort(-rank_by, kind="stable")[:k]
    out = []
    for r, i in enumerate(order, start=1):
        p = dict(idx.passages[i])
        p.update(bm25=float(s["bm25"][i]), dense=float(s["dense"][i]), hybrid=float(hybrid[i]),
                 score=float(rank_by[i]), rank=r)
        out.append(p)
    return out
