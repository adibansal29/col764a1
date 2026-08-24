#!/usr/bin/env python
"""
scripts/crossval.py — how much of the tuned dev score is real?

    python scripts/crossval.py --data data/full

Every parameter in this submission (k1, b, fb_docs, fb_terms, lam) was chosen by
looking at which value scored best across all 50 released dev topics, and the
score then reported is the score on those same 50 topics.  That number is
optimistic by construction: part of it is retrieval quality, part of it is
having fitted the quirks of these particular queries.  The held-out topics are
different queries over the same corpus, so only the first part survives.

Cross-validation separates the two.  Split the topics into folds; for each fold,
choose parameters using only the *other* folds, then score the held-out fold with
that choice.  Every topic is scored exactly once by parameters picked without
having seen it — the same situation as grading day.

Two things come out:

  * an honest performance estimate.  The gap against the all-topics optimum is
    the part of the dev number that will not transfer.
  * parameter stability, which is the more useful signal.  If every fold
    independently lands on the same settings, they are a property of the
    collection. If the folds disagree wildly, the sweep was reading noise and
    the right response is to stop tuning and pick conservative values.

Retrieval is run once per setting, not once per fold: which fold a topic belongs
to has no effect on how it is retrieved, so per-topic scores are cached and the
fold arithmetic is pure averaging over subsets afterwards.  That makes the
cross-validation itself free; the grid pass is the whole cost.

Limitations worth stating: ten topics per fold is small, so individual fold
numbers are noisy even though their average is informative; and this measures
overfitting rather than removing it.  It also cannot see bias shared by all 50
dev topics — if the dev set as a whole is unrepresentative of the held-out set,
nothing here will show it.
"""
import argparse
import itertools
import os
import statistics
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from harness.metrics import evaluate_run
from harness.trec_io import read_qrels, read_queries
from submission import bm25, custom_scorer
from submission.corpus_utils import load_corpus
from submission.indexer import InvertedIndex, tokenize

# Focused around the shipped setting rather than spanning the whole space: the
# question here is whether that choice is stable, not where the optimum is.
K1_VALUES = [1.6, 2.0, 2.4]
B_VALUES = [0.5, 0.6, 0.7]
FB_DOCS_VALUES = [20, 30, 40, 50]
FB_TERMS_VALUES = [20, 30, 50]
LAM_VALUES = [0.3, 0.4, 0.5]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/full")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    queries = read_queries(os.path.join(args.data, "queries_dev.tsv"))
    qrels = read_qrels(os.path.join(args.data, "qrels_dev.txt"))

    print("building index...")
    index = InvertedIndex()
    index.build(load_corpus(os.path.join(args.data, "corpus.jsonl")))
    custom_scorer.build(index)
    print(f"{index!r}\n{len(queries)} topics\n")

    settings = list(itertools.product(K1_VALUES, B_VALUES, FB_DOCS_VALUES,
                                      FB_TERMS_VALUES, LAM_VALUES))
    print(f"evaluating {len(settings)} settings, caching per-topic nDCG@10")

    # setting -> {qid: ndcg}. The relevance model does not depend on lam, so the
    # loop is ordered to compute it once per (k1, b, fb_docs, fb_terms) and reuse
    # it across every lam.
    per_topic = {}
    tokenised = {qid: Counter(tokenize(text)) for qid, text in queries}
    started = time.perf_counter()
    done = 0
    outer = len(K1_VALUES) * len(B_VALUES) * len(FB_DOCS_VALUES) * len(FB_TERMS_VALUES)

    for k1, b, fb_docs, fb_terms in itertools.product(
            K1_VALUES, B_VALUES, FB_DOCS_VALUES, FB_TERMS_VALUES):
        models = {qid: custom_scorer.relevance_model(text, k1, b, fb_docs, fb_terms)
                  for qid, text in queries}
        for lam in LAM_VALUES:
            run = {}
            for qid, _text in queries:
                weights = tokenised[qid]
                expansion = models[qid]
                if expansion:
                    weights = custom_scorer.interpolate(weights, expansion, lam)
                run[qid] = bm25.score_weighted(weights, args.k, k1, b)
            result = evaluate_run(run, qrels, k=args.k)
            per_topic[(k1, b, fb_docs, fb_terms, lam)] = {
                q: m["ndcg@10"] for q, m in result["per_query"].items()
            }
        done += 1
        rate = (time.perf_counter() - started) / done
        print(f"  {done}/{outer} groups, ~{rate * (outer - done):.0f}s left",
              end="\r", flush=True)
    print(" " * 60, end="\r")
    print(f"grid pass took {time.perf_counter() - started:.0f}s\n")

    topic_ids = sorted(per_topic[settings[0]])

    def mean_over(setting, subset):
        scores = per_topic[setting]
        return statistics.mean(scores[q] for q in subset)

    # What we would report if we tuned and scored on the same topics.
    optimistic_setting = max(settings, key=lambda s: mean_over(s, topic_ids))
    optimistic = mean_over(optimistic_setting, topic_ids)

    def cross_validate(fold_count):
        folds = [topic_ids[i::fold_count] for i in range(fold_count)]
        chosen, held_out = [], []
        for fold in folds:
            train = [q for q in topic_ids if q not in set(fold)]
            best = max(settings, key=lambda s: mean_over(s, train))
            chosen.append((best, mean_over(best, train), mean_over(best, fold)))
            held_out.extend(per_topic[best][q] for q in fold)
        return chosen, statistics.mean(held_out)

    folds_chosen, cv_score = cross_validate(args.folds)
    _, loo_score = cross_validate(len(topic_ids))
    shipped = (2.0, 0.6, 40, 30, 0.4)
    shipped_score = mean_over(shipped, topic_ids) if shipped in per_topic else None

    print("=" * 66)
    print("SELECTION BIAS")
    print("=" * 66)
    print(f"  best setting on all {len(topic_ids)} topics (what we report)   {optimistic:.4f}")
    print(f"    -> k1={optimistic_setting[0]} b={optimistic_setting[1]} "
          f"docs={optimistic_setting[2]} terms={optimistic_setting[3]} lam={optimistic_setting[4]}")
    if shipped_score is not None:
        print(f"  the setting actually shipped                        {shipped_score:.4f}")
    print(f"  {args.folds}-fold cross-validated                              {cv_score:.4f}")
    print(f"  leave-one-out cross-validated                       {loo_score:.4f}")
    print(f"\n  optimism (dev optimum - cross-validated):           {optimistic - cv_score:+.4f}")
    print("  = the part of the dev number that comes from having tuned on it")

    print("\n" + "=" * 66)
    print("PARAMETER STABILITY ACROSS FOLDS")
    print("=" * 66)
    print(f"  {'fold':>4} {'k1':>5} {'b':>5} {'docs':>5} {'terms':>6} {'lam':>5} "
          f"{'train':>7} {'test':>7}")
    for i, (setting, train_score, test_score) in enumerate(folds_chosen, 1):
        k1, b, fb_docs, fb_terms, lam = setting
        print(f"  {i:>4} {k1:>5} {b:>5} {fb_docs:>5} {fb_terms:>6} {lam:>5} "
              f"{train_score:>7.4f} {test_score:>7.4f}")

    names = ["k1", "b", "fb_docs", "fb_terms", "lam"]
    print("\n  how often each value was chosen:")
    for position, name in enumerate(names):
        tally = Counter(setting[position] for setting, _, _ in folds_chosen)
        summary = ", ".join(f"{value}x{count}" for value, count in sorted(tally.items()))
        verdict = "stable" if len(tally) == 1 else ("mixed" if len(tally) == 2 else "UNSTABLE")
        print(f"    {name:<9} {summary:<32} {verdict}")


if __name__ == "__main__":
    main()
