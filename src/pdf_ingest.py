"""User PDF -> sections -> passages (same schema as QASPER passages).

Section headings are detected heuristically:
  * a line set in a font noticeably larger than the body text, or
  * a short bold line / short line that starts with section numbering ("3", "3.2", "IV.").
Text after "References"/"Bibliography" is dropped.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path

import pymupdf as fitz

NUMBERED = re.compile(r"^((\d+(\.\d+)*)|([IVX]+))\.?\s+[A-Z][\w\-]")
STOP_HEADINGS = ("references", "bibliography", "acknowledgment", "acknowledgement")
CAPTION = re.compile(r"^(figure|fig\.|table)\s*\d+", re.IGNORECASE)


def _lines(doc) -> list[dict]:
    """Flatten the PDF into text lines with font size, bold flag and block id."""
    out = []
    for pno, page in enumerate(doc):
        for b in page.get_text("dict")["blocks"]:
            if b.get("type") != 0:
                continue
            for line in b["lines"]:
                if abs(line["dir"][0] - 1) > 1e-3:
                    continue  # rotated text, e.g. the arXiv side stamp
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = "".join(s["text"] for s in line["spans"]).strip()  # keep space-only spans
                size = max(s["size"] for s in spans)
                bold = all(("Bold" in s["font"]) or (s["flags"] & 16) for s in spans)
                out.append({"text": text, "size": round(size, 1), "bold": bold,
                            "block": (pno, b["number"]), "page": pno})
    return out


def _is_heading(ln: dict, body: float) -> bool:
    t = ln["text"]
    words = t.split()
    if not (1 <= len(words) <= 12) or t.endswith((".", ",", ";")) and not NUMBERED.match(t):
        return False
    if len(t) < 3 or CAPTION.match(t) or re.fullmatch(r"[\d\W]+", t):
        return False
    if ln["size"] >= body + 1.0:
        return True
    if ln["bold"] and (NUMBERED.match(t) or t.lower() in ("abstract", "introduction", "conclusion", "conclusions")):
        return True
    return bool(NUMBERED.match(t)) and ln["bold"]


def _join(lines: list[str]) -> str:
    text = ""
    for l in lines:
        if text.endswith("-") and l[:1].islower():
            text = text[:-1] + l
        else:
            text = f"{text} {l}" if text else l
    return re.sub(r"\s+", " ", text).strip()


def parse_pdf(path: str | Path) -> dict:
    """Parse a PDF into the paper schema {paper_id, title, abstract, source, paragraphs}."""
    path = Path(path)
    data = path.read_bytes()
    paper_id = "pdf_" + hashlib.sha1(data).hexdigest()[:10]
    doc = fitz.open(stream=data, filetype="pdf")
    lines = _lines(doc)
    if not lines:
        raise ValueError("No extractable text found (is this a scanned PDF?)")

    sizes = Counter()
    for ln in lines:
        sizes[ln["size"]] += len(ln["text"])
    body = sizes.most_common(1)[0][0]

    first_page = [l for l in lines if l["page"] == 0]
    max_size = max(l["size"] for l in first_page)
    title = " ".join(l["text"] for l in first_page if l["size"] == max_size)[:200] or path.stem
    title = (doc.metadata or {}).get("title") or title if len(title) < 5 else title

    paras: list[tuple[str, str]] = []
    section, buf, cur_block = "Front matter", [], None
    captions: list[str] = []

    def flush():
        if buf:
            txt = _join(buf)
            if len(txt.split()) >= 8:
                if CAPTION.match(txt):
                    captions.append(txt)
                else:
                    paras.append((section, txt))
            buf.clear()

    for ln in lines:
        if ln["page"] == 0 and ln["size"] == max_size and ln["size"] > body + 1:
            continue  # title lines
        if ln["size"] < body - 1.5:
            continue  # footnotes, running headers, affiliations
        if _is_heading(ln, body):
            flush()
            section = re.sub(r"^((\d+(\.\d+)*)|([IVX]+))\.?\s+", "", ln["text"]).strip() or ln["text"]
            if section.lower().startswith(STOP_HEADINGS):
                break
            cur_block = None
            continue
        if ln["block"] != cur_block:
            flush()
            cur_block = ln["block"]
        buf.append(ln["text"])
    flush()

    abstract = next((t for s, t in paras if s.lower().startswith("abstract")), "")
    if not abstract and paras:
        abstract = paras[0][1]
    paras += [("Figures/Tables", c) for c in captions]
    return {"paper_id": paper_id, "title": title.strip(), "abstract": abstract[:1500],
            "source": "pdf", "paragraphs": paras}
