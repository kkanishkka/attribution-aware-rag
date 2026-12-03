"""End-to-end: answer_question(paper, question, settings) -> full structured result."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Callable

import config
from src import detector as det
from src.features import answer_features
from src.generator import answer_text, generate
from src.llm import LLM, get_llm
from src.retriever import retrieve
from src.verifier import verify_claims


@dataclass
class Settings:
    k: int = config.TOP_K
    mode: str = "hybrid"
    alpha: float = config.ALPHA
    strategy: str = "paragraph"
    nli_threshold: float = config.NLI_THRESHOLD
    strict_prompt: bool = True
    with_confidence: bool = True
    use_detector: bool = True
    extra: dict = field(default_factory=dict)


def answer_question(paper: dict, question: str, settings: Settings | None = None, llm: LLM | None = None,
                    on_step: Callable[[str], None] | None = None) -> dict:
    """Retrieve -> generate with citations -> verify each claim with NLI -> score with the detector."""
    s = settings or Settings()
    llm = llm or get_llm()
    step = on_step or (lambda _: None)
    t = {}

    t0 = time.time()
    step("Retrieving")
    passages = retrieve(question, paper, k=s.k, mode=s.mode, alpha=s.alpha, strategy=s.strategy)
    t["retrieve"] = time.time() - t0

    t0 = time.time()
    step("Generating")
    gen = generate(llm, question, paper["title"], passages, strict=s.strict_prompt, with_confidence=s.with_confidence)
    t["generate"] = time.time() - t0

    t0 = time.time()
    step("Verifying")
    claims = verify_claims(gen["claims"], passages, s.nli_threshold)
    t["verify"] = time.time() - t0

    result = {
        "paper_id": paper["paper_id"], "title": paper["title"], "question": question,
        "settings": asdict(s), "retrieved": passages, "raw": gen["raw"], "prompt": gen["prompt"],
        "unanswerable": gen["unanswerable"], "short_answer": gen["short_answer"],
        "answer_text": answer_text(gen), "claims": claims, "malformed_tags": gen["malformed_tags"],
        "gen_confidence": gen["gen_confidence"], "confidence_source": gen["confidence_source"],
    }

    t0 = time.time()
    step("Detector scoring")
    if s.use_detector:
        det.score_result(result)
    t["detector"] = time.time() - t0
    result["timings"] = t
    result["trust_score"] = trust_score(result)
    return result


def trust_score(result: dict) -> float | None:
    """Mean per-claim reliability: 1 - P(unsupported) from the detector (NLI entailment if no detector).
    Uncited claims count as 0. None for UNANSWERABLE outputs."""
    claims = result.get("claims") or []
    if result.get("unanswerable") or not claims:
        return None
    vals = []
    for c in claims:
        if c["uncited"]:
            vals.append(0.0)
        elif c.get("detector_prob") is not None:
            vals.append(1 - c["detector_prob"])
        else:
            vals.append(c["nli"]["entailment"])
    return sum(vals) / len(vals)


def citation_feature_rows(result: dict) -> list[dict]:
    return answer_features(result)
