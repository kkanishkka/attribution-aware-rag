"""Precompute the offline demo cache (8 questions) -> data/results/demo_cache.json.

Picks, from the evaluation run: a flagged "right answer, wrong reason" case, a correct abstention on an
unanswerable question, a fully-supported answer, a few others; plus questions on an uploaded arXiv PDF.
Usage:  python scripts/precompute_demo.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests  # noqa: E402

import config  # noqa: E402
from scripts.run_eval import load_rows  # noqa: E402
from src.data_loader import get_papers, get_questions  # noqa: E402
from src.evaluator import gold_check  # noqa: E402
from src.indexer import build_index  # noqa: E402
from src.llm import LLMUnavailable, get_llm  # noqa: E402
from src.pdf_ingest import parse_pdf  # noqa: E402
from src.pipeline import Settings, answer_question  # noqa: E402

PDF_QUESTIONS = [
    "What are the two pre-training tasks used by BERT?",
    "How many layers does BERT-large have?",
]


def scenarios(rows: list[dict]) -> list[tuple[str, list[dict], callable]]:
    """(tag, candidate eval rows, predicate on the freshly scored result) for each demo slot."""
    rawr = [r for r in rows if r.get("answer_correct") and r.get("attribution_correct") is False]
    rawr.sort(key=lambda r: -max((c.get("label", 0) for c in r["citations"]), default=0))
    green = [r for r in rows if r.get("answer_correct") and r.get("attribution_correct")]
    green.sort(key=lambda r: -r["n_claims"])
    flagged = lambda res: any(c.get("flagged") for c in res["claims"])  # noqa: E731
    all_green = lambda res: res["claims"] and all(c["supported"] and not c.get("flagged") for c in res["claims"])  # noqa: E731
    anything = lambda res: True  # noqa: E731
    return [
        ("Right answer, wrong reason", rawr, flagged),
        ("Unanswerable (correct abstention)", [r for r in rows if r["all_unanswerable"] and r["unanswerable"]], anything),
        ("Fully supported", green, all_green),
        ("Right answer, wrong reason", rawr, anything),
        ("Wrong answer", [r for r in rows if not r["all_unanswerable"] and not r.get("answer_correct")
                          and not r["unanswerable"]], anything),
        ("Fully supported", green, all_green),
        ("Answered", [r for r in rows if not r["unanswerable"]], anything),
    ]


def ensure_pdf() -> Path:
    if not config.DEMO_PDF_PATH.exists():
        print("downloading", config.DEMO_PDF_URL)
        r = requests.get(config.DEMO_PDF_URL, timeout=60, headers={"User-Agent": "attrib-rag-demo"})
        r.raise_for_status()
        config.DEMO_PDF_PATH.write_bytes(r.content)
    return config.DEMO_PDF_PATH


def main() -> None:
    rows = load_rows(config.EVAL_ROWS_PATH)
    if not rows:
        sys.exit("Run scripts/run_eval.py first.")
    papers, qmap = get_papers(), {q["qid"]: q for q in get_questions()}
    llm, s = get_llm(), Settings()
    items = []

    n_pdf = 1  # one uploaded-PDF item in the 8-question demo set
    used: set[str] = set()
    for tag, cands, pred in scenarios(rows):
        if len(items) >= config.DEMO_N_QUESTIONS - n_pdf:
            break
        chosen = None
        for r in [c for c in cands if c["qid"] not in used][:15]:
            q = qmap[r["qid"]]
            paper = papers[q["paper_id"]]
            res = answer_question(paper, q["question"], s, llm)
            if chosen is None:
                chosen = (q, paper, res)
            if pred(res):
                chosen = (q, paper, res)
                break
        if chosen is None:
            continue
        q, paper, res = chosen
        used.add(q["qid"])
        res["gold"] = gold_check(res, q, build_index(paper, s.strategy).passages)
        items.append({"source": "qasper", "paper_id": paper["paper_id"], "qid": q["qid"], "question": q["question"],
                      "tag": tag, "result": res})
        print(f"  [{tag}] {q['question'][:70]}")

    pdf_paper = parse_pdf(ensure_pdf())
    try:
        for question in PDF_QUESTIONS[:n_pdf]:
            res = answer_question(pdf_paper, question, s, llm)
            items.append({"source": "pdf", "paper_id": pdf_paper["paper_id"], "qid": None, "question": question,
                          "tag": "Uploaded PDF", "result": res})
            print(f"  [Uploaded PDF] {question}")
        for question in PDF_QUESTIONS[n_pdf:]:  # cache the other sample question too (works offline later)
            answer_question(pdf_paper, question, s, llm)
    except LLMUnavailable as e:
        print(f"  ! PDF questions skipped ({e}). Rerun this script once the quota resets.")

    config.DEMO_CACHE_PATH.write_text(json.dumps({"items": items, "pdf_papers": {pdf_paper["paper_id"]: pdf_paper}}))
    print(f"saved {len(items)} demo items -> {config.DEMO_CACHE_PATH}")


if __name__ == "__main__":
    main()
