#!/usr/bin/env python
"""
scripts/sweep_bm25.py — grid search over BM25's k1 and b on the dev topics.

Produces the parameter search the report asks for (assignment Section 8:
"your parameter search procedure for k1 and b, include a plot of nDCG@10 vs.
the swept parameter").  Not part of the graded interface.

    python scripts/sweep_bm25.py --data data/full
    python scripts/sweep_bm25.py --data data/full --no-refine

Method
------
Coarse grid first, then a finer grid around wherever the coarse pass landed.
Two stages rather than one fine grid because the interesting region turns out
to be small: a uniform fine grid spends most of its time on settings that were
never going to win.

Loop order matters more than it looks.  bm25 caches the per-document length
normalisation keyed on (k1, b), so sweeping settings on the outside and queries
on the inside pays one recompute per setting.  Inverted, it would pay one per
query per setting — the same sweep, roughly fifty times the work.

Reading the result
------------------
The dev set here is 50 topics, so the mean nDCG@10 carries a standard error of
roughly ±0.02.  Differences smaller than that are noise, and picking the single
best cell off a grid that fine is false precision — the argmax of a noisy
surface is not the same thing as the best parameter.

So the recommendation is not the argmax.  Every setting is scored again by the
mean of itself and its neighbours in parameter space, and the best of *those*
wins.  An isolated spike that happens to suit these 50 topics gets averaged
down by the ordinary settings around it; a genuinely good region survives,
because its neighbours are good too.  That is what generalises to the held-out
topics, which is the whole reason the assignment separates dev from held-out
(Section 2, learning objectives).

The raw peak is reported alongside it, alongside how wide the plateau within
one standard error is, so the gap between the two is visible rather than
hidden.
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
from submission import bm25
from submission.corpus_utils import load_corpus
from submission.indexer import InvertedIndex

SHADES = " .:-=+*#%@"


def frange(start, stop, step):
    """Inclusive float range, rounded to kill accumulated binary error."""
    n = int(round((stop - start) / step))
    return [round(start + i * step, 6) for i in range(n + 1)]


def evaluate(queries, qrels, k, k1, b):
    run = {qid: bm25.score(text, k, k1=k1, b=b) for qid, text in queries}
    result = evaluate_run(run, qrels, k=k)
    per_query = [m["ndcg@10"] for m in result["per_query"].values()]
    return result["aggregate"], per_query


def run_grid(queries, qrels, k, k1_values, b_values, seen, label):
    """Evaluate every (k1, b) not already measured. Returns a list of rows."""
    rows = []
    todo = sum(1 for k1 in k1_values for b in b_values if (k1, b) not in seen)
    print(f"{label}: {len(k1_values)} x {len(b_values)} grid, {todo} new settings")
    done = 0
    started = time.perf_counter()

    for k1 in k1_values:
        for b in b_values:
            if (k1, b) in seen:
                continue
            aggregate, per_query = evaluate(queries, qrels, k, k1, b)
            seen[(k1, b)] = aggregate["ndcg@10"]
            rows.append({
                "k1": k1,
                "b": b,
                "ndcg@10": aggregate["ndcg@10"],
                "map@10": aggregate["map@10"],
                "mrr": aggregate["mrr"],
                f"p@{k}": aggregate[f"p@{k}"],
                "per_query_ndcg": per_query,
            })
            done += 1
        if done:
            rate = (time.perf_counter() - started) / done
            print(f"  k1={k1:<5} {done}/{todo} settings, ~{rate*(todo-done):.0f}s left",
                  end="\r", flush=True)
    print(" " * 78, end="\r")
    print(f"  done in {time.perf_counter() - started:.0f}s")
    return rows


def smooth(rows, k1_radius=0.2, b_radius=0.1):
    """Score each setting by the mean nDCG of its neighbourhood.

    A radius in parameter space rather than in grid steps, so the coarse and
    refined passes can be pooled without the mixed resolution mattering.
    """
    smoothed = []
    for row in rows:
        near = [other["ndcg@10"] for other in rows
                if abs(other["k1"] - row["k1"]) <= k1_radius + 1e-9
                and abs(other["b"] - row["b"]) <= b_radius + 1e-9]
        smoothed.append((sum(near) / len(near), len(near), row))
    return smoothed


def heatmap(rows, k1_values, b_values):
    scores = {(r["k1"], r["b"]): r["ndcg@10"] for r in rows}
    present = [scores[(k1, b)] for k1 in k1_values for b in b_values if (k1, b) in scores]
    if not present:
        return
    low, high = min(present), max(present)
    span = (high - low) or 1.0

    print(f"\nnDCG@10 surface  ({SHADES[0]!r}={low:.4f} .. {SHADES[-1]!r}={high:.4f})")
    print("        b=" + "".join(f"{b:<5.2f}" for b in b_values))
    for k1 in k1_values:
        cells = []
        for b in b_values:
            value = scores.get((k1, b))
            if value is None:
                cells.append("     ")
            else:
                shade = SHADES[min(int((value - low) / span * len(SHADES)), len(SHADES) - 1)]
                cells.append(f"{shade}    ")
        print(f"  k1={k1:<5.2f}" + "".join(cells))


def curve(rows, vary, fixed_name, fixed_value, width=52):
    """One-dimensional slice through the grid — the plot the report wants."""
    points = sorted((r[vary], r["ndcg@10"]) for r in rows if r[fixed_name] == fixed_value)
    if len(points) < 2:
        return
    values = [v for _, v in points]
    low, high = min(values), max(values)
    span = (high - low) or 1.0
    print(f"\nnDCG@10 vs {vary}   (at {fixed_name}={fixed_value})")
    for x, value in points:
        bar = "#" * max(1, int((value - low) / span * width))
        print(f"  {vary}={x:<5.2f} {value:.4f} {bar}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/full")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--out", default=os.path.join("runs", "sweep_bm25.csv"))
    parser.add_argument("--no-refine", action="store_true",
                        help="skip the second, finer pass around the coarse optimum")
    parser.add_argument("--k1-max", type=float, default=3.0,
                        help="initial upper bound on k1; extended automatically if the "
                             "optimum lands on it")
    parser.add_argument("--max-extensions", type=int, default=4,
                        help="how many times to widen the k1 range before giving up")
    args = parser.parse_args()

    queries = read_queries(os.path.join(args.data, "queries_dev.tsv"))
    qrels = read_qrels(os.path.join(args.data, "qrels_dev.txt"))

    print("building index...")
    index = InvertedIndex()
    index.build(load_corpus(os.path.join(args.data, "corpus.jsonl")))
    bm25.build(index)
    print(f"{index!r}\n{len(queries)} dev topics\n")

    seen = {}
    step = 0.2
    coarse_k1 = frange(step, args.k1_max, step)
    # b is a proportion of the length ratio, so [0, 1] is its whole domain and
    # needs no extending. k1 has no upper bound, and on a collection where term
    # repetition is genuinely informative the optimum can sit well past the
    # textbook 1.2-2.0 — so if the sweep runs into its own ceiling, move it.
    coarse_b = frange(0.0, 1.0, 0.1)
    rows = run_grid(queries, qrels, args.k, coarse_k1, coarse_b, seen, "coarse")

    for _ in range(args.max_extensions):
        if max(rows, key=lambda r: r["ndcg@10"])["k1"] < max(coarse_k1) - 1e-9:
            break
        extra = frange(max(coarse_k1) + step, max(coarse_k1) + 8 * step, step)
        print(f"\n  ! optimum is sitting on the k1 ceiling ({max(coarse_k1):.1f}); "
              f"extending to {max(extra):.1f}")
        rows += run_grid(queries, qrels, args.k, extra, coarse_b, seen, "extend")
        coarse_k1 += extra
    else:
        print(f"\n  ! still at the k1 ceiling after {args.max_extensions} extensions — "
              f"treat the reported k1 as a lower bound")

    heatmap(rows, coarse_k1, coarse_b)

    peak = max(rows, key=lambda r: r["ndcg@10"])
    centre = max(smooth(rows), key=lambda s: s[0])[2]
    print(f"\ncoarse peak:   k1={peak['k1']}, b={peak['b']}, nDCG@10={peak['ndcg@10']:.4f}")
    print(f"coarse centre: k1={centre['k1']}, b={centre['b']}, nDCG@10={centre['ndcg@10']:.4f}"
          f"   (best neighbourhood — this is what gets refined)")

    if not args.no_refine:
        fine_k1 = [v for v in frange(max(0.05, centre["k1"] - 0.2), centre["k1"] + 0.2, 0.05) if v > 0]
        fine_b = [v for v in frange(max(0.0, centre["b"] - 0.1), min(1.0, centre["b"] + 0.1), 0.025)]
        rows += run_grid(queries, qrels, args.k, fine_k1, fine_b, seen, "\nrefine")

    rows.sort(key=lambda r: -r["ndcg@10"])
    best = rows[0]

    # Standard error of the mean across topics: the resolution limit on any
    # comparison between two settings here.
    per_query = best["per_query_ndcg"]
    stderr = statistics.stdev(per_query) / math.sqrt(len(per_query))

    print(f"\n{'k1':>6} {'b':>6} {'nDCG@10':>9} {'MAP@10':>8} {'MRR':>7} {'P@' + str(args.k):>7}")
    print("-" * 48)
    for row in rows[:10]:
        print(f"{row['k1']:6.2f} {row['b']:6.3f} {row['ndcg@10']:9.4f} "
              f"{row['map@10']:8.4f} {row['mrr']:7.4f} {row[f'p@{args.k}']:7.4f}")

    plateau = [r for r in rows if r["ndcg@10"] >= best["ndcg@10"] - stderr]
    k1_range = (min(r["k1"] for r in plateau), max(r["k1"] for r in plateau))
    b_range = (min(r["b"] for r in plateau), max(r["b"] for r in plateau))

    smoothed_score, neighbours, pick = max(smooth(rows), key=lambda s: s[0])

    print(f"\npeak cell:  k1={best['k1']}, b={best['b']}  ->  nDCG@10 {best['ndcg@10']:.4f}")
    print(f"topic-level standard error: +/-{stderr:.4f} over {len(per_query)} topics")
    print(f"within one standard error:  {len(plateau)} of {len(rows)} settings, "
          f"k1 {k1_range[0]:.2f}-{k1_range[1]:.2f}, b {b_range[0]:.3f}-{b_range[1]:.3f}")
    print(f"\nrecommended (best neighbourhood, not the single best cell):")
    print(f"  SCORER_K1 = {pick['k1']}")
    print(f"  SCORER_B  = {pick['b']}")
    print(f"  nDCG@10 {pick['ndcg@10']:.4f} here, {smoothed_score:.4f} averaged over "
          f"{neighbours} neighbouring settings")
    print(f"  {pick['ndcg@10'] - best['ndcg@10']:+.4f} against the peak cell — "
          f"{'well inside' if abs(pick['ndcg@10'] - best['ndcg@10']) < stderr else 'outside'} "
          f"the +/-{stderr:.4f} noise floor")

    curve(rows, "k1", "b", pick["b"])
    curve(rows, "b", "k1", pick["k1"])

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["k1", "b", "ndcg@10", "map@10", "mrr", f"p@{args.k}"])
        for row in sorted(rows, key=lambda r: (r["k1"], r["b"])):
            writer.writerow([row["k1"], row["b"], f"{row['ndcg@10']:.6f}",
                             f"{row['map@10']:.6f}", f"{row['mrr']:.6f}",
                             f"{row[f'p@{args.k}']:.6f}"])
    print(f"\nfull grid ({len(rows)} settings) written to {args.out}")


if __name__ == "__main__":
    main()
