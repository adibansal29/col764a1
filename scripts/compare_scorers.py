#!/usr/bin/env python
"""
scripts/compare_scorers.py — evaluate BM25, TF-IDF cosine (VSM) and Boolean
retrieval over the same index, on the same topics, with the harness's own
metric code.

This produces the "table comparing Boolean/VSM vs. BM25 performance on the dev
set" the report asks for (assignment Section 8).  Not part of the graded
interface.

Usage:
    python scripts/compare_scorers.py --data data/toy
    python scripts/compare_scorers.py --data data/full
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from harness.metrics import evaluate_run
from harness.trec_io import read_qrels, read_queries
from submission import bm25, boolean_vsm
from submission.corpus_utils import load_corpus
from submission.indexer import InvertedIndex


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/toy", help="directory holding corpus/queries/qrels")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--k1", type=float, default=1.2)
    parser.add_argument("--b", type=float, default=0.75)
    args = parser.parse_args()

    corpus_path = os.path.join(args.data, "corpus.jsonl")
    queries = read_queries(os.path.join(args.data, "queries_dev.tsv"))
    qrels = read_qrels(os.path.join(args.data, "qrels_dev.txt"))

    index = InvertedIndex()
    index.build(load_corpus(corpus_path))
    bm25.build(index)
    boolean_vsm.build(index)
    print(f"{index!r}\n")

    t0 = time.perf_counter()
    boolean_vsm.precompute_norms()
    norm_seconds = time.perf_counter() - t0

    runs = {}

    def timed(label, fn):
        t0 = time.perf_counter()
        run = {qid: fn(text) for qid, text in queries}
        runs[label] = (run, (time.perf_counter() - t0) / len(queries))

    timed(f"BM25 (k1={args.k1}, b={args.b})",
          lambda q: bm25.score(q, args.k, k1=args.k1, b=args.b))
    timed("TF-IDF cosine (VSM)", lambda q: boolean_vsm.vsm_score(q, args.k))

    # Boolean returns a set, not a ranking. Scoring it at all means imposing an
    # order, and corpus order is the only one it justifies — so these numbers
    # say what unranked retrieval is worth under a rank-sensitive metric, which
    # is the point of putting it in the table.
    for mode in ("and", "or"):
        timed(
            f"Boolean {mode.upper()} (unranked)",
            lambda q, m=mode: [(doc_id, 1.0)
                               for doc_id in boolean_vsm.boolean_search(q, m)[:args.k]],
        )

    header = f"{'scorer':32} {'nDCG@10':>8} {'MAP@10':>8} {'MRR':>7} {'P@10':>7} {'ms/query':>9}"
    print(header)
    print("-" * len(header))
    for label, (run, seconds) in runs.items():
        agg = evaluate_run(run, qrels, k=args.k)["aggregate"]
        print(f"{label:32} {agg['ndcg@10']:8.4f} {agg['map@10']:8.4f} "
              f"{agg['mrr']:7.4f} {agg[f'p@{args.k}']:7.4f} {seconds*1000:9.2f}")

    print(f"\n(document norms for VSM precomputed in {norm_seconds:.2f}s, "
          f"one pass over every posting)")

    matched = [len(boolean_vsm.boolean_search(text, "and")) for _qid, text in queries]
    print(f"Boolean AND matches per query: min {min(matched)}, "
          f"median {sorted(matched)[len(matched)//2]}, max {max(matched)}")


if __name__ == "__main__":
    main()
