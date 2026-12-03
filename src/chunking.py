"""Chunking strategies that turn a paper's paragraphs into retrievable passages.

All strategies take the same input — a list of (section, paragraph_text) — and return passages
with the shared schema {pid, paper_id, section, text}.
"""
from __future__ import annotations

import config


def _make(paper_id: str, items: list[tuple[str, str]]) -> list[dict]:
    return [{"pid": f"P{i + 1}", "paper_id": paper_id, "section": sec, "text": txt}
            for i, (sec, txt) in enumerate(items) if txt.strip()]


def paragraph_chunks(paper_id: str, paras: list[tuple[str, str]]) -> list[dict]:
    """One passage per paragraph (the natural unit of QASPER evidence)."""
    return _make(paper_id, paras)


def fixed_token_chunks(paper_id: str, paras: list[tuple[str, str]],
                       size: int = config.FIXED_CHUNK_TOKENS,
                       overlap: int = config.FIXED_CHUNK_OVERLAP) -> list[dict]:
    """Sliding window of ~`size` whitespace tokens over the whole paper, ignoring paragraph borders.

    The section of a chunk is the section of its first token.
    """
    words: list[tuple[str, str]] = [(w, sec) for sec, txt in paras for w in txt.split()]
    items, step = [], max(1, size - overlap)
    for start in range(0, len(words), step):
        window = words[start:start + size]
        if not window:
            break
        items.append((window[0][1], " ".join(w for w, _ in window)))
        if start + size >= len(words):
            break
    return _make(paper_id, items)


def section_merged_chunks(paper_id: str, paras: list[tuple[str, str]],
                          max_words: int = config.SECTION_MAX_WORDS) -> list[dict]:
    """Merge consecutive paragraphs of the same section, capped at `max_words` (NLI input limit)."""
    items: list[tuple[str, str]] = []
    cur_sec, buf = None, []
    for sec, txt in paras:
        n_buf = sum(len(t.split()) for t in buf)
        if sec != cur_sec or (buf and n_buf + len(txt.split()) > max_words):
            if buf:
                items.append((cur_sec, " ".join(buf)))
            cur_sec, buf = sec, []
        buf.append(txt)
    if buf:
        items.append((cur_sec, " ".join(buf)))
    return _make(paper_id, items)


STRATEGIES = {
    "paragraph": paragraph_chunks,
    "fixed": fixed_token_chunks,
    "section": section_merged_chunks,
}


def chunk(paper_id: str, paras: list[tuple[str, str]], strategy: str = "paragraph") -> list[dict]:
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown chunking strategy: {strategy}")
    return STRATEGIES[strategy](paper_id, paras)
