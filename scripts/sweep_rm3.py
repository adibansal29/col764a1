#!/usr/bin/env python
"""
scripts/sweep_rm3.py — grid search over the RM3 feedback parameters.

    python scripts/sweep_rm3.py --data data/full
    python scripts/sweep_rm3.py --data data/full --k1 2.0 --b 0.6

Three parameters, swept at fixed k1/b:

    fb_docs    how many top documents the relevance model reads
    fb_terms   how many expansion terms survive into the new query
    lam        weight kept on the original query, 1.0 being no expansion at all

k1 and b are held fixed rather than swept jointly. The full space is five
dimensional and mostly empty; the cheaper and standard move is coordinate
descent — tune BM25, tune feedback on top of it, then re-check BM25 once at the
new setting to confirm it has not drifted.

Same reading as scripts/sweep_bm25.py: 50 topics puts a standard error of
roughly +/-0.035 on mean nDCG@10, so the single best cell of a grid this size is
not a meaningful winner. The recommendation is the best *neighbourhood* — every
setting rescored by the mean of its neighbours, so an isolated spike that
happens to suit these topics gets averaged away and a genuinely good region
survives.

Feedback also has a failure mode plain BM25 does not: if the top documents are
wrong, the model learns the wrong vocabulary and the second retrieval confidently
goes further wrong. So this reports how many topics each setting *hurts* against
no expansion, not just the mean — a setting that gains on average by wrecking a
handful of topics is not the same as one that helps broadly.
"""
import argparse
import csv
import math
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from harness.metrics import evaluate_run
from harness.trec_io import read_qrels, read_queries
from submission import bm25, custom_scorer
from submission.corpus_utils import load_corpus
from submission.indexer import InvertedIndex


def per_query_ndcg(run, qrels):
    result = evaluate_run(run, qrels, k=10)
    return result["aggregate"], {q: m["ndcg@10"] for q, m in result["per_query"].items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/full")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--k1", type=float, default=2.0)
    parser.add_argument("--b", type=float, default=0.6)
    parser.add_argument("--out", default=os.path.join("runs", "sweep_rm3.csv"))
    args = parser.parse_args()

    queries = read_queries(os.path.join(args.data, "queries_dev.tsv"))
    qrels = read_qrels(os.path.join(args.data, "qrels_dev.txt"))

    print("building index...")
    index = InvertedIndex()
    index.build(load_corpus(os.path.join(args.data, "corpus.jsonl")))
    started = time.perf_counter()
    custom_scorer.build(index)
    print(f"{index!r}\n{custom_scorer._forward!r}\ntranspose took {time.perf_counter()-started:.1f}s")
    print(f"{len(queries)} dev topics, k1={args.k1} b={args.b}\n")

    baseline_run = {q: bm25.score(t, args.k, args.k1, args.b) for q, t in queries}
    baseline_agg, baseline_per_q = per_query_ndcg(baseline_run, qrels)
    print(f"no expansion: nDCG@10 {baseline_agg['ndcg@10']:.4f}\n")

    fb_docs_values = [5, 10, 15, 20, 30]
    fb_terms_values = [10, 20, 30, 50, 75, 100]
    lam_values = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]

    rows = []
    total = len(fb_docs_values) * len(fb_terms_values) * len(lam_values)
    done = 0
    started = time.perf_counter()

    for fb_docs in fb_docs_values:
        for fb_terms in fb_terms_values:
            for lam in lam_values:
                t0 = time.perf_counter()
                run = {q: custom_scorer.score(t, args.k, args.k1, args.b,
                                              fb_docs=fb_docs, fb_terms=fb_terms, lam=lam)
                       for q, t in queries}
                latency = (time.perf_counter() - t0) / len(queries) * 1000
                aggregate, per_q = per_query_ndcg(run, qrels)
                hurt = sum(1 for q, v in per_q.items() if v < baseline_per_q.get(q, 0.0) - 1e-9)
                rows.append({
                    "fb_docs": fb_docs, "fb_terms": fb_terms, "lam": lam,
                    "ndcg@10": aggregate["ndcg@10"], "map@10": aggregate["map@10"],
                    f"p@{args.k}": aggregate[f"p@{args.k}"], "mrr": aggregate["mrr"],
                    "hurt": hurt, "ms": latency, "per_query": per_q,
                })
                done += 1
                rate = (time.perf_counter() - started) / done
                print(f"  {done}/{total}  d={fb_docs:<3} t={fb_terms:<4} lam={lam}  "
                      f"nDCG {aggregate['ndcg@10']:.4f}  ~{rate*(total-done):.0f}s left",
                      end="\r", flush=True)
    print(" " * 88, end="\r")
    print(f"swept {total} settings in {time.perf_counter()-started:.0f}s\n")

    rows.sort(key=lambda r: -r["ndcg@10"])
    best = rows[0]
    values = list(best["per_query"].values())
    stderr = statistics.stdev(values) / math.sqrt(len(values))

    header = (f"{'docs':>5} {'terms':>6} {'lam':>5} {'nDCG@10':>9} {'MAP@10':>8} "
              f"{'P@10':>7} {'hurt':>5} {'ms/q':>7}")
    print(header)
    print("-" * len(header))
    for row in rows[:12]:
        print(f"{row['fb_docs']:5} {row['fb_terms']:6} {row['lam']:5} "
              f"{row['ndcg@10']:9.4f} {row['map@10']:8.4f} {row[f'p@{args.k}']:7.4f} "
              f"{row['hurt']:5} {row['ms']:7.1f}")

    # Neighbourhood = one grid step in each of the three directions.
    def neighbours(row):
        di = fb_docs_values.index(row["fb_docs"])
        ti = fb_terms_values.index(row["fb_terms"])
        li = lam_values.index(row["lam"])
        return [o for o in rows
                if abs(fb_docs_values.index(o["fb_docs"]) - di) <= 1
                and abs(fb_terms_values.index(o["fb_terms"]) - ti) <= 1
                and abs(lam_values.index(o["lam"]) - li) <= 1]

    smoothed = [(sum(o["ndcg@10"] for o in neighbours(r)) / len(neighbours(r)), r)
                for r in rows]
    smoothed_score, pick = max(smoothed, key=lambda pair: pair[0])

    plateau = [r for r in rows if r["ndcg@10"] >= best["ndcg@10"] - stderr]
    print(f"\npeak cell:  docs={best['fb_docs']} terms={best['fb_terms']} "
          f"lam={best['lam']}  ->  nDCG@10 {best['ndcg@10']:.4f}")
    print(f"topic-level standard error: +/-{stderr:.4f} over {len(values)} topics")
    print(f"within one standard error:  {len(plateau)} of {len(rows)} settings")
    print(f"\nrecommended (best neighbourhood, not the single best cell):")
    print(f"  FB_DOCS  = {pick['fb_docs']}")
    print(f"  FB_TERMS = {pick['fb_terms']}")
    print(f"  LAMBDA   = {pick['lam']}")
    print(f"  nDCG@10 {pick['ndcg@10']:.4f} here, {smoothed_score:.4f} across its neighbourhood")
    print(f"  {pick['ndcg@10'] - baseline_agg['ndcg@10']:+.4f} against no expansion, "
          f"{pick['ndcg@10'] - best['ndcg@10']:+.4f} against the peak cell")
    print(f"  hurts {pick['hurt']} of {len(values)} topics, costs {pick['ms']:.1f} ms/query")

    for name, values_list in (("fb_docs", fb_docs_values), ("fb_terms", fb_terms_values),
                              ("lam", lam_values)):
        fixed = {k: pick[k] for k in ("fb_docs", "fb_terms", "lam") if k != name}
        line = [(r[name], r["ndcg@10"]) for r in rows
                if all(r[k] == v for k, v in fixed.items())]
        line.sort()
        if len(line) < 2:
            continue
        lo = min(v for _, v in line)
        hi = max(v for _, v in line)
        span = (hi - lo) or 1.0
        print(f"\nnDCG@10 vs {name}   ({', '.join(f'{k}={v}' for k, v in fixed.items())})")
        for x, value in line:
            print(f"  {name}={x:<6} {value:.4f} {'#' * max(1, int((value-lo)/span*46))}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["fb_docs", "fb_terms", "lam", "ndcg@10", "map@10",
                         f"p@{args.k}", "mrr", "topics_hurt", "ms_per_query"])
        for row in sorted(rows, key=lambda r: (r["fb_docs"], r["fb_terms"], r["lam"])):
            writer.writerow([row["fb_docs"], row["fb_terms"], row["lam"],
                             f"{row['ndcg@10']:.6f}", f"{row['map@10']:.6f}",
                             f"{row[f'p@{args.k}']:.6f}", f"{row['mrr']:.6f}",
                             row["hurt"], f"{row['ms']:.2f}"])
    print(f"\nfull grid ({len(rows)} settings) written to {args.out}")


if __name__ == "__main__":
    main()
