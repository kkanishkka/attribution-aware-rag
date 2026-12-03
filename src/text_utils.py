"""Small text helpers shared by retrieval, evaluation and features (SQuAD-style normalisation)."""
from __future__ import annotations

import re
import string
from collections import Counter

from rouge_score import rouge_scorer

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCT = set(string.punctuation)
_TAG_RE = re.compile(r"\[\s*P?\s*\d+(?:\s*[,;]\s*P?\s*\d+)*\s*\]|\(\s*P\s*\d+(?:\s*[,;]\s*P?\s*\d+)*\s*\)",
                     re.IGNORECASE)
_ROUGE = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

STOPWORDS = set("""a an the of and or to in on for with by from at as is are was were be been being this that these
those it its we our they their there here which who whom what when where how why than then also into over under
not no can could would should may might will shall do does did done such using use used based via per each both
between while within without about after before more most less other some any all""".split())


def normalize_answer(s: str) -> str:
    """Lower-case, strip punctuation/articles/extra whitespace (SQuAD normalisation)."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def tokens(s: str) -> list[str]:
    return normalize_answer(s).split()


def content_tokens(s: str) -> list[str]:
    return [t for t in tokens(s) if t not in STOPWORDS]


def token_f1(pred: str, gold: str) -> float:
    p, g = tokens(pred), tokens(gold)
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def exact_match(pred: str, gold: str) -> float:
    return float(normalize_answer(pred) == normalize_answer(gold))


def containment(gold: str, passage: str) -> float:
    """Fraction of the gold text's content-token set that appears in the passage."""
    g = set(content_tokens(gold))
    if not g:
        return 0.0
    return len(g & set(content_tokens(passage))) / len(g)


def jaccard(a: str, b: str) -> float:
    sa, sb = set(content_tokens(a)), set(content_tokens(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def rouge_l(a: str, b: str) -> float:
    if not a.strip() or not b.strip():
        return 0.0
    return _ROUGE.score(b, a)["rougeL"].fmeasure


def strip_tags(s: str) -> str:
    """Remove [P#] citation tags and tidy whitespace."""
    s = _TAG_RE.sub("", s)
    return re.sub(r"\s+([.,;:!?])", r"\1", re.sub(r"\s{2,}", " ", s)).strip()


def bm25_tokenize(s: str) -> list[str]:
    return content_tokens(s)


def section_category(section: str) -> str:
    """Map a free-form section heading to a coarse category for analysis."""
    s = (section or "").lower()
    rules = [
        ("Abstract", ("abstract",)),
        ("Introduction", ("intro", "motivation", "background")),
        ("Related Work", ("related", "prior work", "previous work", "literature")),
        ("Figures/Tables", ("figure", "table")),
        ("Data", ("data", "corpus", "corpora", "annotation", "collection")),
        ("Method", ("method", "model", "approach", "architecture", "framework", "system", "proposed", "task",
                    "problem", "formulation", "feature", "training", "algorithm")),
        ("Experiments", ("experiment", "setup", "setting", "implementation", "baseline", "evaluation", "metric")),
        ("Results/Analysis", ("result", "analysis", "discussion", "ablation", "error", "performance", "comparison")),
        ("Conclusion", ("conclusion", "future", "summary", "limitation")),
    ]
    for cat, keys in rules:
        if any(k in s for k in keys):
            return cat
    return "Other"
