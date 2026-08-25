#!/usr/bin/env python
"""
scripts/eval_feedback_variants.py — the ablation behind the "reformulations
measured and rejected" note in submission/custom_scorer.py.

    python scripts/eval_feedback_variants.py --data data/full

Two changes to how the relevance model is formed, evaluated factorially at the
shipped (k1, b, fb_docs, fb_terms, lam):

    contrast   weight feedback documents by (score - weakest score) instead of
               by raw score share, so the first-pass ranking discriminates
               harder within the feedback set
    df guards  drop expansion candidates with df above a fraction of N (the
               collection-wide words) or below a floor (one-document noise)

Both are textbook-reasonable on a general collection; the point of this script
is that both *measurably hurt on this one* (see the custom_scorer.py docstring
for the numbers and the reading). The variant model builders live here rather
than as toggles in the submission so the shipped code keeps exactly one
formulation; this file is the receipt that the alternatives were tried.

Selection bias is handled the same way scripts/crossval.py handles it —
leave-one-out over topics: pick the best cell without the held-out topic,
score the held-out topic under that pick, average. A cell that only wins by
fitting particular topics loses its wins exactly when they are held out.

Ran 2026-08-24: the unmodified formulation (contrast off, guards off) wins,
and LOO picks it on all 50 folds.
"""
import argparse
import itertools
import math
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from heapq import nlargest
from operator import itemgetter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from harness.metrics import evaluate_run
from harness.trec_io import read_qrels, read_queries
from submission import bm25, custom_scorer
from submission.corpus_utils import load_corpus
from submission.indexer import InvertedIndex, tokenize

K1, B = 2.0, 0.6
FB_DOCS, FB_TERMS, LAM = 40, 30, 0.4

CONTRAST_VALUES = [False, True]
DF_CAP_VALUES = [1.0, 0.25, 0.10, 0.05]   # 1.0 = no cap
MIN_DF_VALUES = [1, 3]                    # 1  = no floor

OLD = (False, 1.0, 1)                     # the shipped formulation


def variant_relevance_model(index, forward, query, contrast, df_cap, min_df):
    """custom_scorer.relevance_model with the two experimental knobs applied.

    Deliberately a reimplementation against the same public index surface, so
    the submission module carries no experiment-only parameters.
    """
    query_weights = Counter(tokenize(query))
    if not query_weights:
        return None
    feedback = bm25.top_doc_ints(query_weights, FB_DOCS, K1, B)
    if not feedback:
        return None

    if contrast:
        floor = min(score for _, score in feedback)
        weighted = [(doc_int, score - floor) for doc_int, score in feedback]
        total = sum(weight for _, weight in weighted)
        if total <= 0.0:
            weighted = [(doc_int, 1.0) for doc_int, _ in feedback]
            total = float(len(weighted))
    else:
        weighted = feedback
        total = sum(score for _, score in feedback)
        if total <= 0.0:
            return None

    doc_lengths = index.doc_lengths
    model = defaultdict(float)
    for doc_int, weight in weighted:
        if weight <= 0.0:
            continue
        length = doc_lengths[doc_int]
        if not length:
            continue
        doc_weight = weight / total
        term_ids, term_freqs = forward.terms(doc_int)
        for term_id, tf in zip(term_ids.tolist(), term_freqs.tolist()):
            model[term_id] += doc_weight * tf / length
    if not model:
        return None

    dfs = index.document_frequencies
    max_df = df_cap * index.N
    eligible = [(tid, w) for tid, w in model.items()
                if min_df <= dfs[tid] <= max_df]
    if not eligible:
        return None
    top_terms = nlargest(FB_TERMS, eligible, key=itemgetter(1))
    mass = sum(w for _, w in top_terms)
    if mass <= 0.0:
        return None
    vocabulary = index.vocabulary
    return {vocabulary[tid]: w / mass for tid, w in top_terms}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/full")
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    queries = read_queries(os.path.join(args.data, "queries_dev.tsv"))
    qrels = read_qrels(os.path.join(args.data, "qrels_dev.txt"))

    print("building index...")
    index = InvertedIndex()
    index.build(load_corpus(os.path.join(args.data, "corpus.jsonl")))
    custom_scorer.build(index)
    forward = custom_scorer._forward
    if forward is None:
        print("forward index unavailable (NumPy missing); nothing to ablate.")
        return
    print(f"{index!r}\n{len(queries)} topics\n")

    tokenised = {qid: Counter(tokenize(text)) for qid, text in queries}

    plain = {qid: bm25.score_weighted(tokenised[qid], args.k, K1, B)
             for qid, _ in queries}
    plain_ndcg = evaluate_run(plain, qrels, k=args.k)["aggregate"]["ndcg@10"]
    print(f"plain BM25 (no expansion): nDCG@10 {plain_ndcg:.4f}\n")

    settings = list(itertools.product(CONTRAST_VALUES, DF_CAP_VALUES, MIN_DF_VALUES))
    per_topic = {}
    started = time.perf_counter()
    for done, (contrast, cap, min_df) in enumerate(settings, 1):
        run = {}
        for qid, text in queries:
            weights = tokenised[qid]
            expansion = variant_relevance_model(index, forward, text,
                                                contrast, cap, min_df)
            if expansion:
                weights = custom_scorer.interpolate(weights, expansion, LAM)
            run[qid] = bm25.score_weighted(weights, args.k, K1, B)
        result = evaluate_run(run, qrels, k=args.k)
        per_topic[(contrast, cap, min_df)] = {
            q: m["ndcg@10"] for q, m in result["per_query"].items()
        }
        print(f"  {done}/{len(settings)} evaluated", end="\r", flush=True)
    print(f"grid pass took {time.perf_counter() - started:.0f}s{' ' * 20}\n")

    topic_ids = sorted(per_topic[OLD])
    old_scores = per_topic[OLD]

    def stats_against_old(setting):
        diffs = [per_topic[setting][q] - old_scores[q] for q in topic_ids]
        mean_diff = statistics.mean(diffs)
        spread = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
        t = mean_diff / (spread / math.sqrt(len(diffs))) if spread > 0 else 0.0
        helped = sum(1 for d in diffs if d > 1e-9)
        hurt = sum(1 for d in diffs if d < -1e-9)
        return mean_diff, t, helped, hurt

    header = (f"{'contrast':>9} {'df_cap':>7} {'min_df':>7} {'nDCG@10':>9} "
              f"{'vs old':>8} {'t':>6} {'helped':>7} {'hurt':>5}")
    print(header)
    print("-" * len(header))
    ranked = sorted(settings,
                    key=lambda s: -statistics.mean(per_topic[s][q] for q in topic_ids))
    for setting in ranked:
        contrast, cap, min_df = setting
        mean_ndcg = statistics.mean(per_topic[setting][q] for q in topic_ids)
        mean_diff, t, helped, hurt = stats_against_old(setting)
        marker = "  <- shipped" if setting == OLD else ""
        print(f"{str(contrast):>9} {cap:>7} {min_df:>7} {mean_ndcg:>9.4f} "
              f"{mean_diff:>+8.4f} {t:>6.2f} {helped:>7} {hurt:>5}{marker}")

    held_out = []
    picks = Counter()
    for held in topic_ids:
        train = [q for q in topic_ids if q != held]
        best = max(settings,
                   key=lambda s: statistics.mean(per_topic[s][q] for q in train))
        picks[best] += 1
        held_out.append(per_topic[best][held])
    loo = statistics.mean(held_out)
    full_best = ranked[0]
    full_best_score = statistics.mean(per_topic[full_best][q] for q in topic_ids)

    print(f"\nfull-set argmax:      {full_best}  ->  {full_best_score:.4f}")
    print(f"leave-one-out score:  {loo:.4f}  (optimism {full_best_score - loo:+.4f})")
    print("LOO picks: " + ", ".join(f"{s}x{n}" for s, n in picks.most_common()))


if __name__ == "__main__":
    main()
