"""Select the QASPER subset and build BM25 + FAISS indexes for every paper and chunking strategy.

Usage:  python scripts/build_index.py [--rebuild]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src.data_loader import build_subset, load_subset  # noqa: E402
from src.indexer import build_index  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="re-select the subset and re-embed everything")
    args = ap.parse_args()
    t0 = time.time()
    data = build_subset() if args.rebuild or not config.PROCESSED_PATH.exists() else load_subset()
    qs = data["questions"]
    n_un = sum(q["all_unanswerable"] for q in qs)
    print(f"QASPER {data['split']} split: {len(data['papers'])} papers, {len(qs)} questions "
          f"({n_un} unanswerable, {len(qs) - n_un} answerable)")
    for strategy in config.CHUNKING_STRATEGIES:
        sizes = [len(build_index(p, strategy, force=args.rebuild).passages) for p in data["papers"].values()]
        print(f"  {strategy:9s}: {sum(sizes)} passages (avg {sum(sizes) / len(sizes):.1f}/paper)")
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
