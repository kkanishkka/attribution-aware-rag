"""Evaluate the system on N_EVAL QASPER questions -> data/results/eval_rows.jsonl + eval_summary.json.

Resumable: questions already present in the jsonl are skipped.
Usage:  python scripts/run_eval.py [--n 5]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src.data_loader import get_papers, get_questions  # noqa: E402
from src.detector import label_citation  # noqa: E402
from src.evaluator import (answer_metrics, attribution_metrics, cited_section, gold_entailment, gold_pids,  # noqa: E402
                           retrieval_metrics, summarize)
from src.features import answer_features  # noqa: E402
from src.indexer import build_index  # noqa: E402
from src.llm import get_llm  # noqa: E402
from src.pipeline import Settings, answer_question  # noqa: E402


def evaluate_question(q: dict, paper: dict, s: Settings, llm) -> dict:
    """Run the pipeline on one QASPER question and compute every metric + labeled citation rows."""
    res = answer_question(paper, q["question"], s, llm)
    all_passages = build_index(paper, s.strategy).passages
    per_ann = gold_pids(q, all_passages)
    union = sorted({p for a in per_ann for p in a}, key=lambda x: int(x[1:]))
    retrieved = [p["pid"] for p in res["retrieved"]]

    row = {"qid": q["qid"], "paper_id": q["paper_id"], "question": q["question"], "answer_type": q["answer_type"],
           "all_unanswerable": q["all_unanswerable"], "gold_answers": q["gold_answers"], "gold_pids": union,
           "gold_pids_per_annotation": per_ann, "unanswerable": res["unanswerable"],
           "short_answer": res["short_answer"], "answer_text": res["answer_text"]}
    row.update(retrieval_metrics(retrieved, per_ann) if not q["all_unanswerable"] else
               {"precision_at_k": None, "recall_at_k": None, "gold_retrieved": None})
    am = answer_metrics(res, q)
    row.update(f1=am["f1"], em=am["em"], answer_correct=am["correct"])
    row.update(attribution_metrics(res))
    row["cited_section"] = cited_section(res) if res["claims"] else "none"
    row["gen_confidence"] = res["gen_confidence"]

    # labeled citations (detector training data) — only where gold evidence could be located
    citations = []
    if not q["all_unanswerable"] and union and res["claims"]:
        by_pid = {p["pid"]: p for p in all_passages}
        g_ent = gold_entailment(res["claims"], [by_pid[p] for p in union])
        for c, ge in zip(res["claims"], g_ent):
            c["gold_entail"] = ge
        claims = {c["idx"]: c for c in res["claims"]}
        for f in answer_features(res):
            c = claims[f["claim_idx"]]
            is_gold = f["pid"] in union
            citations.append({**f, "paper_id": q["paper_id"], "qid": q["qid"], "cited_is_gold": is_gold,
                              "gold_entail": c["gold_entail"],
                              "label": label_citation(is_gold, f["nli_entail"], c["gold_entail"])})
    row["citations"] = citations
    res.pop("prompt", None)
    row["result"] = res
    return row


def load_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def run(questions: list[dict], s: Settings, out_path: Path, offline: bool = False, verbose: bool = True) -> list[dict]:
    """Evaluate `questions`, appending to `out_path` and skipping rows already there (resumable)."""
    papers, llm = get_papers(), get_llm(offline=offline)
    done = {r["qid"] for r in load_rows(out_path)}
    todo = [q for q in questions if q["qid"] not in done]
    if verbose:
        print(f"{len(done)} done, {len(todo)} to go -> {out_path.name}")
    with out_path.open("a") as fh:
        for i, q in enumerate(todo, 1):
            t0 = time.time()
            try:
                row = evaluate_question(q, papers[q["paper_id"]], s, llm)
            except Exception as e:  # noqa: BLE001 - keep progress; rerun to resume
                print(f"  ! stopped at {q['qid']}: {type(e).__name__}: {str(e)[:200]}\n  Rerun to resume.")
                break
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if verbose:
                print(f"  [{i}/{len(todo)}] {q['qid'][:10]} F1={row['f1']:.2f} "
                      f"attr={row['attribution_precision']} unans={row['unanswerable']} "
                      f"({time.time() - t0:.1f}s, llm calls={llm.stats['calls']}, hits={llm.stats['hits']})")
    keep = {q["qid"] for q in questions}
    return [r for r in load_rows(out_path) if r["qid"] in keep]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=config.N_EVAL)
    args = ap.parse_args()
    questions = get_questions(args.n)
    rows = run(questions, Settings(), config.EVAL_ROWS_PATH)
    if len(rows) < len(questions):
        print(f"Only {len(rows)}/{len(questions)} evaluated; summary covers those.")
    summary = summarize(rows)
    summary["settings"] = Settings().__dict__ | {"llm_provider": get_llm().provider, "llm_model": get_llm().model}
    summary["n_labeled_citations"] = sum(len(r["citations"]) for r in rows)
    config.EVAL_SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    s = summary
    print("\n=== Evaluation summary ===")
    print(f"questions={s['n_questions']} answerable={s['n_answerable']} answered={s['n_answered']}")
    print(f"Retrieval  P@k={s['retrieval']['precision_at_k']:.3f}  R@k={s['retrieval']['recall_at_k']:.3f}")
    print(f"Answer     F1={s['answer']['f1']:.3f}  EM={s['answer']['em']:.3f}  acc={s['answer']['accuracy']:.3f}")
    print(f"Attribution precision={s['attribution']['attribution_precision']}  coverage={s['attribution']['citation_coverage']}")
    print(f"Abstention P={s['abstention']['precision']}  R={s['abstention']['recall']}")
    print(f"2x2 = {s['matrix']['values']}")
    print(f"RIGHT ANSWER, WRONG REASON: {s['rawr']['count']} = {s['rawr']['rate_of_answered']} of answered, "
          f"{s['rawr']['rate_of_correct']} of correct answers")
    print(f"labeled citations: {summary['n_labeled_citations']}")


if __name__ == "__main__":
    main()
