# Attribution-Aware Retrieval-Augmented Question Answering for Scientific Literature

> RAG systems attach citations to claims, but nobody checks whether the cited passage actually **supports**
> the claim. This project builds a citation-emitting RAG system over full-text research papers, measures
> **answer**, **retrieval** and **attribution** correctness independently, quantifies the dangerous
> **"right answer, wrong reason"** failure, and trains a lightweight **Attribution Failure Detector** that flags
> unreliable citations using only inference-time signals.

<!-- RESULTS:START -->
<!-- RESULTS:END -->

---

## 1. Setup

```bash
cd attrib-rag
python3.11 -m venv .venv && source .venv/bin/activate     # Python 3.10+ (brew install python@3.11)
pip install -r requirements.txt
cp .env.example .env    # then add GEMINI_API_KEY=...  (or GROQ_API_KEY=...)
```

`.env` keys:

| Variable | Meaning |
|---|---|
| `GROQ_API_KEY` | used first if set |
| `GEMINI_API_KEY` | used if Groq is not set |
| `LLM_PROVIDER` | `groq` or `gemini` to force one (this project's results use `gemini`) |
| `LLM_SLEEP_SECONDS` | minimum gap between live calls (default 4.2 s = 14 req/min, under the 15 RPM free tier) |

Model names live in `config.py` (`GEMINI_MODEL = gemini-3.5-flash-lite`, `GROQ_MODEL = openai/gpt-oss-120b`;
both checked against the providers' model lists on 2026-10-09).

## 2. Run everything (in this order)

```bash
python scripts/build_index.py        # select 60 QASPER papers / 150 questions, build BM25+FAISS indexes (3 chunkings)
python scripts/run_eval.py --n 5     # smoke test
python scripts/run_eval.py           # full evaluation  -> data/results/eval_rows.jsonl, eval_summary.json
python scripts/train_detector.py     # detector         -> models/detector.joblib, models/detector_report.json
python scripts/run_ablations.py      # ablations        -> data/results/ablations.json
python scripts/make_figures.py       # figures + tables -> report_assets/
python scripts/precompute_demo.py    # offline demo cache (8 questions incl. one uploaded arXiv PDF)
streamlit run app.py                 # demo UI (Demo mode is ON by default and works offline)
```

Every script is **resumable**: rows already in a `.jsonl` are skipped, and every LLM call is cached on disk
(`data/cache/llm/<sha256(prompt, params)>.json`), so re-running costs nothing. If the free tier rate-limits a
run, just re-run the same command.

Approximate runtimes on an M-series Mac (CPU only): index build ≈ 1 min, evaluation ≈ 45 min (bounded by the
15 requests/min free tier — 4 LLM calls per question), detector < 1 min, ablations ≈ 25 min, figures ≈ 10 s.
A live question in the UI takes ≈ 15–20 s (4 rate-limited LLM calls + NLI); cached questions take < 1 s.

## 3. Architecture

![architecture](report_assets/fig_architecture.png)

```
attrib-rag/
  app.py                    Streamlit UI (5 tabs)
  config.py                 every path, model name and hyper-parameter
  src/data_loader.py        QASPER loading, paper/question selection, gold answers + evidence
  src/pdf_ingest.py         user PDF -> sections (font-size / numbering heuristics) -> passages
  src/chunking.py           paragraph | fixed 200-token (50 overlap) | section-merged (≤350 words)
  src/indexer.py            per-paper BM25 + FAISS (bge-small), cached on disk
  src/retriever.py          bm25 | dense | hybrid = α·minmax(BM25) + (1-α)·minmax(cos)
  src/llm.py                Groq/Gemini provider, disk cache, retries, backoff, rate limiting
  src/generator.py          citation-constrained prompt, claim + [P#] parsing, UNANSWERABLE, confidence
  src/verifier.py           NLI (DeBERTa-v3 cross-encoder) per claim–citation pair
  src/features.py           16 inference-time detector features
  src/detector.py           labels, paper-wise split, LR/RF/GB vs NLI baseline, grouped CV, inference
  src/evaluator.py          all metrics, 2×2 matrix, failure characterisation
  src/pipeline.py           answer_question(paper, question, settings) -> structured result
  scripts/                  build_index, run_eval, train_detector, run_ablations, make_figures, precompute_demo
```

**Pipeline for one question**

1. **Retrieve** top-k passages from the paper (hybrid by default; all three scores and the rank are kept).
2. **Generate** with a citation-constrained prompt: answer only from the passages, start with
   `SHORT ANSWER:`, then 1–3 sentences that each end with `[P#]` tags, or output exactly `UNANSWERABLE`.
3. **Parse** sentences into claims; tags that are missing or point to passages that were not retrieved make
   the claim **uncited**.
4. **Verify** each claim with NLI: premise = cited passage, hypothesis = claim without tags. A multi-cite claim
   takes the max entailment. **Supported** ⇔ entailment ≥ 0.5.
5. **Score** each citation with the detector → `Reliable` / `Flagged: likely unsupported (p)`.
6. **Trust score** = mean over claims of (1 − P(unsupported)); uncited claims count as 0.

**Generation confidence.** The spec asks for token log-probs when the provider exposes them. Groq's
`openai/gpt-oss-*` and Gemini `gemini-3.5-flash-lite` (the model used) do not (`Logprobs is not enabled for this
model`), so we use the **self-consistency** fallback: 3 extra samples at temperature 0.7 (cached), confidence =
mean agreement (token-F1 of the short answers; abstain-vs-answer agreement for UNANSWERABLE).

## 4. Evaluation protocol

| Dimension | Metric | Definition |
|---|---|---|
| Retrieval | precision@k / recall@k | a passage matches a gold evidence paragraph if ≥ 60% of the evidence's content words appear in it. Precision vs. the union of annotators' evidence; recall = max over annotators (as in QASPER's evidence-F1). |
| Answer | token-F1, EM | SQuAD normalisation, max over all gold answers, max over (short answer, full answer). Yes/No gold answers are compared on the first word. An answer is **correct** if F1 ≥ 0.5. |
| Attribution | attribution precision, citation coverage | % of claims whose cited passage entails them; % of claims with any valid citation. An answer is **attribution-correct** if *all* its claims are supported. |
| Abstention | precision / recall | predicting UNANSWERABLE vs. questions every annotator marked unanswerable |

**2×2 matrix** over answerable questions the system answered: answer correct × attribution correct.
**Headline**: % of answers that are *right answer, wrong reason*.

**Failure characterisation**: P(attribution wrong | answer right) broken down by answer type, question length,
section of the cited passage, whether gold evidence was retrieved, and number of claims.

## 5. The detector labeling rule (training only)

Gold evidence is used **only to create training labels** — never as a feature. For each claim–citation pair:

> A citation is **UNSUPPORTED** if
> **(a)** the cited passage does **not** entail the claim **but** the gold evidence does, **or**
> **(b)** the cited passage is **not** gold evidence **and** the gold evidence does not entail the claim either.
> Otherwise it is **SUPPORTED**. ("entails" = NLI entailment ≥ 0.5; gold entailment = max over the expert
> evidence paragraphs.)

| cited passage entails? | cited is gold? | gold entails? | label | intuition |
|---|---|---|---|---|
| no | – | **yes** | **unsupported** (a) | the support exists, but the model cited the wrong passage |
| – | **no** | **no** | **unsupported** (b) | neither the citation nor the expert evidence backs the claim → off-evidence claim |
| yes | – | yes | supported | properly grounded |
| yes / no | yes | no | supported | cites the expert's own evidence; NLI just misses the paraphrase |
| yes | no | no | unsupported (b) | a non-evidence passage "supports" something the experts didn't base the answer on |

**Example.** *Q: "Which datasets do they use?"* Claim: *"They evaluate on SST-2 and IMDB [P12]."*
P12 is the Related-Work paragraph that mentions SST-2 (entailment 0.22) and is not gold evidence; the gold
evidence paragraph P20 ("We evaluate on SST-2 and IMDB …") entails the claim (0.97). Rule (a) fires →
**unsupported**: right answer, wrong reason.

**Training.** Train/test split **by paper** (70/30, `GroupShuffleSplit`, no paper in both). Models: NLI-threshold
baseline vs Logistic Regression vs Random Forest vs Gradient Boosting (xgboost was skipped: on macOS it needs a
system OpenMP library and is optional in the spec). Class weights are balanced and the *unsupported* class is
up-weighted ×2 because a **false negative** (certifying a bad citation) is the costlier error. The decision
threshold is tuned on **out-of-fold predictions on the training papers** to reach recall ≥ 0.8, then applied
unchanged to the held-out papers. We also report **5-fold grouped CV** (grouped by paper) mean ± std, and select
the best model by CV PR-AUC.

**Features (16, all available at inference time):** NLI entailment / neutral / contradiction for the cited
passage; hybrid, BM25 and dense scores of the cited passage; its rank; is-top-1; hybrid score gap to the top
passage; Jaccard and ROUGE-L between claim and passage; claim length; number of citations; generation
confidence; the **best entailment of any other retrieved passage**; and the entailment margin (cited − best other).

## 6. Design decisions & deviations (documented ambiguities)

* **N_EVAL raised to 150 (N_PAPERS 60).** With the specified 60 questions the run produced only ≈48 labeled
  citations (< 100, with ≈4 unsupported), because ~40% of answerable questions were (correctly) abstained on
  when retrieval missed the evidence. Raising N_EVAL was the spec's own suggested remedy. N_ABLATION stays 30.
* **LLM: Gemini `gemini-3.5-flash-lite`.** The Groq key available during development was rejected for inference
  (401), and Gemini 2.5 models are closed to new users; `gemini-3.5-flash-lite` was the fastest available model.
* **Question selection.** "Answerable" = every annotator answered and gave evidence; "unanswerable" = every
  annotator marked it unanswerable (ambiguous questions are excluded). 20% of the sample is unanswerable;
  questions are interleaved 4:1 so the first 30 (the ablation subset) stay stratified.
* **Passages** include the abstract and figure/table captions (QASPER evidence often cites tables as
  `FLOAT SELECTED: Table 2 …`).
* **Short answer + explanation format.** QASPER gold answers are short spans; scoring a 3-sentence explanation
  against them with token-F1 would under-count correct answers, so the prompt asks for a short answer first and
  F1 takes the max of the short and full answer.
* **Hybrid α = 0.5** is kept as specified even though dense-only retrieval is stronger on paragraph chunks — the
  ablation reports this honestly.
* **macOS segfault fix.** `faiss` and `torch` ship different OpenMP runtimes; importing `torch` first and pinning
  faiss to one thread (`src/indexer.py`) avoids a crash.

<!-- DEMO:START -->
<!-- DEMO:END -->

## References

1. Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS.
2. Rashkin et al. (2023). *Measuring Attribution in Natural Language Generation Models* (AIS). Computational Linguistics.
3. Bohnet et al. (2022). *Attributed Question Answering: Evaluation and Modeling for Attributed LLMs.* arXiv:2212.08037.
4. Gao et al. (2023). *Enabling Large Language Models to Generate Text with Citations* (ALCE). EMNLP.
5. Liu, Zhang & Liang (2023). *Evaluating Verifiability in Generative Search Engines.* Findings of EMNLP.
6. Huang et al. (2025). *A Survey on Hallucination in Large Language Models.* ACM TOIS.
7. Dasigi et al. (2021). *A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers* (QASPER). NAACL.
