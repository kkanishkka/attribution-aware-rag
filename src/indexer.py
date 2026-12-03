"""Per-paper BM25 + FAISS indexes, built once and cached on disk (embeddings) and in memory."""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

import torch  # noqa: F401  (load torch's OpenMP before faiss's — avoids a macOS segfault)
import faiss
import numpy as np
from rank_bm25 import BM25Okapi

import config
from src.data_loader import get_passages
from src.text_utils import bm25_tokenize

faiss.omp_set_num_threads(1)  # indexes are tiny; avoids OpenMP clashes with torch


@lru_cache(maxsize=1)
def get_embedder():
    """Load the bge-small sentence embedder once (CPU)."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBED_MODEL, device=config.DEVICE)


def embed_passages(texts: list[str]) -> np.ndarray:
    vecs = get_embedder().encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vecs, dtype="float32")


def embed_query(q: str) -> np.ndarray:
    v = get_embedder().encode([config.BGE_QUERY_PREFIX + q], normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(v, dtype="float32")


@dataclass
class PaperIndex:
    passages: list[dict]
    bm25: BM25Okapi
    faiss_index: faiss.Index


_MEM: dict[tuple[str, str], PaperIndex] = {}


def build_index(paper: dict, strategy: str = "paragraph", force: bool = False) -> PaperIndex:
    """Build (or load) the BM25 + FAISS index of one paper for one chunking strategy."""
    key = (paper["paper_id"], strategy)
    if key in _MEM and not force:
        return _MEM[key]
    d = config.INDEX_DIR / strategy
    d.mkdir(parents=True, exist_ok=True)
    p_json, p_emb = d / f"{paper['paper_id']}.json", d / f"{paper['paper_id']}.npy"

    if p_json.exists() and p_emb.exists() and not force:
        passages = json.loads(p_json.read_text())
        emb = np.load(p_emb)
    else:
        passages = get_passages(paper, strategy)
        emb = embed_passages([p["text"] for p in passages])
        p_json.write_text(json.dumps(passages))
        np.save(p_emb, emb)

    index = faiss.IndexFlatIP(emb.shape[1])  # cosine similarity on normalised vectors
    index.add(emb)
    bm25 = BM25Okapi([bm25_tokenize(p["text"]) or ["_"] for p in passages])
    _MEM[key] = PaperIndex(passages, bm25, index)
    return _MEM[key]
