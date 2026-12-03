"""QASPER loading, paper/question selection, section-aware paragraphs, gold answers and evidence."""
from __future__ import annotations

import json
import random
from functools import lru_cache

import config
from src.chunking import chunk

FLOAT_PREFIX = "FLOAT SELECTED:"


# ---------------------------------------------------------------- raw loading
def load_raw_split():
    """Load the QASPER test split (falls back to validation). Returns (split_name, dataset)."""
    from datasets import load_dataset

    last_err = None
    for split in ("test", "validation"):
        for kwargs in ({"revision": config.QASPER_PARQUET_REVISION}, {}):
            try:
                ds = load_dataset(config.QASPER_NAME, split=split, **kwargs)
                return split, ds
            except Exception as e:  # noqa: BLE001 - try the next loading route
                last_err = e
    raise RuntimeError(f"Could not load QASPER: {last_err}")


def _as_records(d: dict) -> list[dict]:
    """Turn a dict-of-lists (HF nested feature) into a list of dicts."""
    if isinstance(d, list):
        return d
    keys = list(d.keys())
    n = len(d[keys[0]]) if keys else 0
    return [{k: d[k][i] for k in keys} for i in range(n)]


def paper_paragraphs(row: dict) -> list[tuple[str, str]]:
    """(section, paragraph) list: abstract, body paragraphs, then figure/table captions."""
    paras: list[tuple[str, str]] = [("Abstract", row["abstract"].strip())]
    ft = row["full_text"]
    for sec, ps in zip(ft["section_name"], ft["paragraphs"]):
        sec = (sec or "Body").split(":::")[-1].strip() or "Body"
        for p in ps:
            if p and p.strip():
                paras.append((sec, p.strip()))
    fat = row.get("figures_and_tables") or {}
    for cap in fat.get("caption", []) if isinstance(fat, dict) else []:
        if cap and cap.strip():
            paras.append(("Figures/Tables", cap.strip()))
    return paras


def _annotation(ans: dict) -> dict:
    """Normalise one annotator's answer into {type, text, evidence}."""
    evidence = [e.replace(FLOAT_PREFIX, "").strip() for e in (ans.get("evidence") or []) if e and e.strip()]
    if ans.get("unanswerable"):
        return {"type": "unanswerable", "text": "UNANSWERABLE", "evidence": []}
    spans = [s for s in (ans.get("extractive_spans") or []) if s and s.strip()]
    if spans:
        return {"type": "extractive", "text": ", ".join(spans), "evidence": evidence}
    if ans.get("free_form_answer", "").strip():
        return {"type": "abstractive", "text": ans["free_form_answer"].strip(), "evidence": evidence}
    if ans.get("yes_no") is not None:
        return {"type": "yes_no", "text": "Yes" if ans["yes_no"] else "No", "evidence": evidence}
    return {"type": "none", "text": "", "evidence": evidence}


def paper_questions(row: dict) -> list[dict]:
    """All questions of a paper with every gold annotation preserved."""
    out = []
    for qa in _as_records(row["qas"]):
        anns = [_annotation(a["answer"] if "answer" in a else a) for a in _as_records(qa["answers"])]
        anns = [a for a in anns if a["type"] != "none"]
        if not anns:
            continue
        answerable = [a for a in anns if a["type"] != "unanswerable"]
        out.append({
            "qid": qa["question_id"],
            "paper_id": row["id"],
            "question": qa["question"].strip(),
            "annotations": anns,
            "all_unanswerable": len(answerable) == 0,
            "clean_answerable": len(answerable) == len(anns) and all(a["evidence"] for a in anns),
            "answer_type": "unanswerable" if not answerable else answerable[0]["type"],
            "gold_answers": [a["text"] for a in answerable] or ["UNANSWERABLE"],
            "gold_evidence": [a["evidence"] for a in answerable],
        })
    return out


# ---------------------------------------------------------------- selection
def build_subset() -> dict:
    """Select N_PAPERS papers with both answerable and unanswerable questions and a stratified
    sample of N_EVAL questions (UNANSWERABLE_FRACTION unanswerable). Saves processed JSON."""
    split, ds = load_raw_split()
    rng = random.Random(config.SEED)
    order = list(range(len(ds)))
    rng.shuffle(order)

    papers, ans_pool, un_pool = {}, [], []
    for idx in order:
        row = ds[idx]
        qs = paper_questions(row)
        ans = [q for q in qs if q["clean_answerable"]]
        un = [q for q in qs if q["all_unanswerable"]]
        if not ans or not un:
            continue
        paras = paper_paragraphs(row)
        papers[row["id"]] = {
            "paper_id": row["id"], "title": row["title"].strip(), "abstract": row["abstract"].strip(),
            "source": "qasper", "paragraphs": paras,
        }
        rng.shuffle(ans)
        rng.shuffle(un)
        ans_pool.append(ans)
        un_pool.append(un[0])
        if len(papers) >= config.N_PAPERS:
            break

    n_un = round(config.N_EVAL * config.UNANSWERABLE_FRACTION)
    n_ans = config.N_EVAL - n_un
    unans = un_pool[:n_un]
    # round-robin over papers so answerable questions are spread evenly
    answerable, depth = [], 0
    while len(answerable) < n_ans and depth < 50:
        for pool in ans_pool:
            if depth < len(pool) and len(answerable) < n_ans:
                answerable.append(pool[depth])
        depth += 1
    rng.shuffle(answerable)
    rng.shuffle(unans)
    # interleave (4 answerable : 1 unanswerable) so any prefix (e.g. the ablation subset) stays stratified
    questions, ai, ui = [], 0, 0
    while ai < len(answerable) or ui < len(unans):
        for _ in range(4):
            if ai < len(answerable):
                questions.append(answerable[ai]); ai += 1
        if ui < len(unans):
            questions.append(unans[ui]); ui += 1

    used = {q["paper_id"] for q in questions}
    data = {"split": split, "papers": {k: v for k, v in papers.items() if k in used}, "questions": questions}
    config.PROCESSED_PATH.write_text(json.dumps(data, indent=1))
    return data


@lru_cache(maxsize=1)
def load_subset() -> dict:
    """Load the processed subset (building it on first use)."""
    if config.PROCESSED_PATH.exists():
        return json.loads(config.PROCESSED_PATH.read_text())
    return build_subset()


def get_papers() -> dict:
    return load_subset()["papers"]


def get_questions(n: int | None = None) -> list[dict]:
    qs = load_subset()["questions"]
    return qs[:n] if n else qs


def get_passages(paper: dict, strategy: str = "paragraph") -> list[dict]:
    """Passages for a paper (QASPER or uploaded PDF) under the given chunking strategy."""
    paras = [tuple(p) for p in paper["paragraphs"]]
    return chunk(paper["paper_id"], paras, strategy)
