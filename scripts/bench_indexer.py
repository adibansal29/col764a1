#!/usr/bin/env python
"""
scripts/bench_indexer.py — build/save/load submission.indexer.InvertedIndex
directly against a corpus, outside the harness.

Not part of the graded interface; a dev tool for checking index-build time
and on-disk size (assignment Section 7) before submission/retrieve.py is
wired up to call it, or any time you want a quick read on those numbers
without going through the full harness + metrics path.

Usage:
    python scripts/bench_indexer.py data/full/corpus.jsonl
    python scripts/bench_indexer.py data/toy/corpus.jsonl
"""
import argparse
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from submission.indexer import InvertedIndex
from submission.corpus_utils import load_corpus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", help="path to a corpus.jsonl file")
    parser.add_argument(
        "--index-dir", default=None,
        help="where to write the index (default: a throwaway temp dir)",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    corpus = load_corpus(args.corpus)
    print(f"load_corpus(): {time.perf_counter()-t0:6.1f}s   {len(corpus):,} docs")

    idx = InvertedIndex()
    t0 = time.perf_counter()
    idx.build(corpus)
    build_s = time.perf_counter() - t0
    print(f"build():       {build_s:6.1f}s   {idx!r}")

    index_dir = args.index_dir or tempfile.mkdtemp(prefix="a1_index_")
    t0 = time.perf_counter()
    idx.save(index_dir)
    save_s = time.perf_counter() - t0
    size = sum(
        os.path.getsize(os.path.join(dp, fn))
        for dp, _dn, fns in os.walk(index_dir)
        for fn in fns
    )
    print(f"save():        {save_s:6.1f}s   {size/1e6:.1f} MB on disk  ({index_dir})")
    print(f"\n-> build_index() wall clock would be ~{build_s + save_s:.0f}s")
    print(f"-> index_dir size (graded, Section 7): {size:,} bytes ({size/1e6:.1f} MB)\n")

    for fn in sorted(os.listdir(index_dir)):
        print(f"   {fn:16s} {os.path.getsize(os.path.join(index_dir, fn)):>12,} B")

    t0 = time.perf_counter()
    reloaded = InvertedIndex.load(index_dir)
    print(f"\nload():        {time.perf_counter()-t0:6.2f}s  (fresh object, from disk only)")

    assert reloaded.N == idx.N and reloaded.doc_ids == idx.doc_ids
    print("round-trip check: reloaded index matches the built one")


if __name__ == "__main__":
    main()
