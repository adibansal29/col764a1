#!/usr/bin/env python
"""
scripts/eval_title_weight.py — does boosting each document's opening tokens
(a title proxy) improve ranking?

    python scripts/eval_title_weight.py --data data/full

The corpus embeds each paper's title as the first words of `text`: every
sampled document opens with one, but 0 of 171,332 documents contain a newline
and many have no punctuation between title and abstract, so exact title
extraction is impossible. The implementable version is positional: count the
first K indexed tokens of every document `w` times (BM25F-by-duplication),
with document length including the duplicates so tf mass and length
normalisation stay consistent.

The boost lives here, not in the submission: during each variant's build this
script swaps `indexer.tokenize` for a wrapper that appends (w-1) copies of the
first K tokens, which produces exactly the same term counts and document
length as doing the duplication inside `InvertedIndex.build()`. The query side
is untouched — bm25/custom_scorer bind their own reference to the real
tokenize at import time, and the patch is removed after each build anyway.

Grid: K in {8, 16} (titles here run ~8-16 words), w in {2, 3}, plus the
unboosted baseline. Decision rule as in every other experiment here: paired
per-topic differences, and leave-one-out cross-validation over the grid.

Ran 2026-08-25: every variant loses, monotonically in boost strength — plain
BM25 0.6725 -> 0.6459 and BM25+RM3 0.7387 -> 0.6899 at the strongest boost —
and LOO picks the unboosted baseline on all 50 folds. See docs/EXPERIMENTS.md
for the reading.
"""
import argparse
import gc
import math
import os
import shutil
import statistics
import sys
import tempfile
import time
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from harness.metrics import evaluate_run
from harness.trec_io import read_qrels, read_queries
from submission import bm25, custom_scorer
from submission import indexer as indexer_module
from submission.corpus_utils import iter_corpus
from submission.indexer import InvertedIndex, tokenize as real_tokenize

K1, B = 2.0, 0.6
FB_DOCS, FB_TERMS, LAM = 40, 30, 0.4

VARIANTS = [(0, 1), (8, 2), (16, 2), (8, 3), (16, 3)]   # (head_tokens, head_weight)
BASELINE = (0, 1)


def build_boosted(corpus_path, head_tokens, head_weight):
    """Build an index with the first `head_tokens` indexed tokens of every
    document counted `head_weight` times."""
    if head_weight > 1 and head_tokens > 0:
        extra = head_weight - 1

        def boosted_tokenize(text):
            tokens = real_tokenize(text)
            return tokens + tokens[:head_tokens] * extra

        indexer_module.tokenize = boosted_tokenize
    try:
        index = InvertedIndex()
        index.build(iter_corpus(corpus_path))
    finally:
        indexer_module.tokenize = real_tokenize
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/full")
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    corpus_path = os.path.join(args.data, "corpus.jsonl")
    queries = read_queries(os.path.join(args.data, "queries_dev.tsv"))
    qrels = read_qrels(os.path.join(args.data, "qrels_dev.txt"))

    per_topic = {}
    summary = {}

    for head_tokens, head_weight in VARIANTS:
        label = f"K={head_tokens} w={head_weight}"
        t0 = time.perf_counter()
        index = build_boosted(corpus_path, head_tokens, head_weight)
        build_s = time.perf_counter() - t0
        custom_scorer.build(index)
        bm25.warm(K1, B)

        tmp = tempfile.mkdtemp(prefix="a1_title_")
        try:
            index.save(tmp)
            size = sum(os.path.getsize(os.path.join(tmp, f)) for f in os.listdir(tmp))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

        plain = {q: bm25.score(t, args.k, K1, B) for q, t in queries}
        plain_ndcg = evaluate_run(plain, qrels, k=args.k)["aggregate"]["ndcg@10"]

        t0 = time.perf_counter()
        run = {q: custom_scorer.score(t, args.k, K1, B,
                                      fb_docs=FB_DOCS, fb_terms=FB_TERMS, lam=LAM)
               for q, t in queries}
        ms = (time.perf_counter() - t0) / len(queries) * 1000
        result = evaluate_run(run, qrels, k=args.k)

        per_topic[(head_tokens, head_weight)] = {
            q: m["ndcg@10"] for q, m in result["per_query"].items()
        }
        summary[(head_tokens, head_weight)] = dict(
            plain=plain_ndcg, rm3=result["aggregate"]["ndcg@10"], ms=ms,
            size=size, build=build_s, avgdl=index.avg_doc_len,
        )
        print(f"{label:11}  plain {plain_ndcg:.4f}   rm3 {result['aggregate']['ndcg@10']:.4f}   "
              f"avgdl {index.avg_doc_len:6.1f}   {ms:5.1f} ms/q   "
              f"{size/1e6:5.1f} MB   build {build_s:5.1f}s", flush=True)

        del index, plain, run, result
        gc.collect()

    topic_ids = sorted(per_topic[BASELINE])
    base = per_topic[BASELINE]

    print()
    header = (f"{'variant':>11} {'RM3 nDCG@10':>12} {'vs base':>9} {'t':>6} "
              f"{'helped':>7} {'hurt':>5}")
    print(header)
    print("-" * len(header))
    for variant in VARIANTS:
        scores = per_topic[variant]
        diffs = [scores[q] - base[q] for q in topic_ids]
        mean_diff = statistics.mean(diffs)
        spread = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
        t = mean_diff / (spread / math.sqrt(len(diffs))) if spread > 0 else 0.0
        helped = sum(1 for d in diffs if d > 1e-9)
        hurt = sum(1 for d in diffs if d < -1e-9)
        label = f"K={variant[0]} w={variant[1]}"
        marker = "  <- baseline" if variant == BASELINE else ""
        print(f"{label:>11} {summary[variant]['rm3']:>12.4f} {mean_diff:>+9.4f} "
              f"{t:>6.2f} {helped:>7} {hurt:>5}{marker}")

    held_out = []
    picks = Counter()
    for held in topic_ids:
        train = [q for q in topic_ids if q != held]
        best = max(VARIANTS,
                   key=lambda v: statistics.mean(per_topic[v][q] for q in train))
        picks[best] += 1
        held_out.append(per_topic[best][held])
    loo = statistics.mean(held_out)
    base_mean = statistics.mean(base[q] for q in topic_ids)

    print(f"\nleave-one-out over the grid: {loo:.4f}   "
          f"(never boosting: {base_mean:.4f}, so LOO delta {loo - base_mean:+.4f})")
    print("LOO picks: " + ", ".join(f"K={k} w={w} x{n}" for (k, w), n in picks.most_common()))


if __name__ == "__main__":
    main()
