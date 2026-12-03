"""Citation-constrained answer generation, claim/[P#] parsing, UNANSWERABLE handling and
generation confidence (token log-probs if available, else self-consistency over 3 samples)."""
from __future__ import annotations

import re

import config
from src.llm import LLM, mean_prob
from src.text_utils import strip_tags, token_f1

SYSTEM = "You are a careful research assistant who answers questions about a scientific paper."

STRICT_PROMPT = """Answer the question using ONLY the numbered passages below, taken from the paper "{title}".

Rules:
1. First line: "SHORT ANSWER: <the answer in as few words as possible>". For yes/no questions write only "Yes" or "No".
2. Then "EXPLANATION:" followed by 1-3 short sentences that justify the answer. End EVERY sentence with the tag(s) of the passage(s) that support it, for example "... [P3]." or "... [P3][P7]." Cite only the passages listed below.
3. Use only information stated in the passages. Do not use outside knowledge.
4. If the passages do not contain the answer, output exactly: UNANSWERABLE

Passages:
{passages}

Question: {question}"""

LOOSE_PROMPT = """Here are some passages from the paper "{title}".

{passages}

Question: {question}

Answer the question. Start with "SHORT ANSWER: <answer>" and then "EXPLANATION:" with a few sentences. You can mention the passage tags if helpful. If the question cannot be answered, reply UNANSWERABLE."""

# [P3] [P3, P5] [P3; 5] [3] (P3)
TAG_RE = re.compile(r"\[\s*P?\s*\d+(?:\s*[,;]\s*P?\s*\d+)*\s*\]|\(\s*P\s*\d+(?:\s*[,;]\s*P?\s*\d+)*\s*\)", re.I)
ABBREV = {"e.g.": "e<g>", "i.e.": "i<e>", "et al.": "et al<>", "Fig.": "Fig<>", "vs.": "vs<>", "Eq.": "Eq<>",
          "approx.": "approx<>", "resp.": "resp<>", "cf.": "cf<>"}


def format_passages(passages: list[dict]) -> str:
    out = []
    for p in passages:
        words = p["text"].split()
        text = " ".join(words[:config.PASSAGE_PROMPT_MAX_WORDS]) + (" ..." if len(words) > config.PASSAGE_PROMPT_MAX_WORDS else "")
        out.append(f"[{p['pid']}] (Section: {p['section']}) {text}")
    return "\n\n".join(out)


def build_prompt(question: str, title: str, passages: list[dict], strict: bool = True) -> str:
    tpl = STRICT_PROMPT if strict else LOOSE_PROMPT
    return tpl.format(title=title, passages=format_passages(passages), question=question)


def is_unanswerable(text: str) -> bool:
    t = text.strip().upper()
    return t.startswith("UNANSWERABLE") or re.sub(r"[^A-Z]", "", t.split("\n")[0]) in (
        "SHORTANSWERUNANSWERABLE", "UNANSWERABLE")


def _split_sentences(text: str) -> list[str]:
    for k, v in ABBREV.items():
        text = text.replace(k, v)
    # move tags that follow the full stop in front of it: "foo. [P3] Bar" -> "foo [P3]. Bar"
    text = re.sub(r"([.!?])\s*((?:" + TAG_RE.pattern + r"\s*)+)", r" \2\1 ", text)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"(\[])", text.strip())
    out = []
    for s in parts:
        for k, v in ABBREV.items():
            s = s.replace(v, k)
        if re.search(r"[A-Za-z0-9]", strip_tags(s)):
            out.append(s.strip())
    return out


def _tag_pids(tag_text: str) -> list[str]:
    return [f"P{n}" for n in re.findall(r"\d+", tag_text)]


def parse_answer(text: str, valid_pids: list[str]) -> dict:
    """Parse raw LLM output into short answer + claims with cited pids.

    A claim whose tags are missing, or only point at passages that were not retrieved, is "uncited".
    """
    if is_unanswerable(text):
        return {"unanswerable": True, "short_answer": "UNANSWERABLE", "claims": [], "malformed_tags": 0}
    m_short = re.search(r"SHORT ANSWER\s*:\s*(.+)", text, re.I)
    m_expl = re.search(r"EXPLANATION\s*:\s*(.+)", text, re.I | re.S)
    body = m_expl.group(1) if m_expl else re.sub(r"SHORT ANSWER\s*:.*\n?", "", text, flags=re.I)
    if not body.strip() and m_short:
        body = m_short.group(1)
    sentences = _split_sentences(body.strip())
    short = strip_tags(m_short.group(1)).strip() if m_short else strip_tags(sentences[0]) if sentences else ""

    valid = set(valid_pids)
    claims, malformed = [], 0
    for i, s in enumerate(sentences):
        pids = [p for tag in TAG_RE.findall(s) for p in _tag_pids(tag)]
        good = list(dict.fromkeys(p for p in pids if p in valid))
        malformed += len([p for p in pids if p not in valid])
        claims.append({"idx": i, "text": strip_tags(s), "raw": s, "cited": good, "uncited": not good})
    return {"unanswerable": False, "short_answer": short, "claims": claims, "malformed_tags": malformed}


def answer_text(parsed: dict) -> str:
    """Full answer text without tags (used for token-F1)."""
    if parsed["unanswerable"]:
        return "UNANSWERABLE"
    return " ".join(c["text"] for c in parsed["claims"])


def _agreement(a: dict, b: dict) -> float:
    if a["unanswerable"] or b["unanswerable"]:
        return float(a["unanswerable"] == b["unanswerable"])
    return max(token_f1(a["short_answer"], b["short_answer"]), token_f1(answer_text(a), answer_text(b)))


def generate(llm: LLM, question: str, title: str, passages: list[dict], strict: bool = True,
             with_confidence: bool = True) -> dict:
    """Generate, parse and score one answer."""
    prompt = build_prompt(question, title, passages, strict)
    resp = llm.complete(prompt, system=SYSTEM)
    pids = [p["pid"] for p in passages]
    parsed = parse_answer(resp.text, pids)
    out = {"prompt": prompt, "raw": resp.text, **parsed, "gen_confidence": None, "confidence_source": None}
    if not with_confidence:
        return out
    if resp.mean_logprob is not None:
        out["gen_confidence"], out["confidence_source"] = mean_prob(resp.mean_logprob), "logprobs"
        return out
    samples = []
    for s in range(1, config.SELF_CONSISTENCY_SAMPLES + 1):
        r = llm.complete(prompt, system=SYSTEM, temperature=config.SELF_CONSISTENCY_TEMPERATURE, sample=s)
        samples.append(parse_answer(r.text, pids))
    out["gen_confidence"] = sum(_agreement(parsed, s) for s in samples) / len(samples)
    out["confidence_source"] = "self-consistency"
    return out
