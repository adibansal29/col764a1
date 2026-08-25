"""
submission/retrieve.py — THE REQUIRED COMPETITION ENTRYPOINT.

The grading harness only ever imports and calls the three functions below.
Their names and signatures are fixed by the assignment (Section 5 of the
assignment spec, "Submission Interface & Conformance Checking") — do not
rename them, change their signatures, or move them out of this file.

    build_index(corpus_path: str, index_dir: str) -> None
        Called once, in its own process, with the path to a corpus.jsonl
        file (see data/README.md) and a directory to write the index into.
        Timed as the "index build time" efficiency metric, and the on-disk
        byte size of index_dir once it returns is the "index size" score
        (assignment Section 7).

    load_index(index_dir: str) -> None
        Called once, in a fresh process, before any retrieve() calls.
        Reconstructs everything retrieve() needs from index_dir — and only
        index_dir; there is no leftover state from build_index() to fall
        back on. Timed as "index load time".

    retrieve(query: str, k: int = 10) -> List[Tuple[str, float]]
        Called once per query, after load_index() has run in the same
        process. Returns up to k (doc_id, score) pairs, best first. This is
        exactly the ranking the harness scores with nDCG@10 / MAP@10.

What this submission actually does
----------------------------------
build_index() constructs the inverted index in submission/indexer.py and
persists it; load_index() reads it back and hands it to the scorers, which
cache whatever they derive from it (IDF values, length norms) in the query
process rather than on disk. retrieve() ranks with BM25.

The scorer and its parameters are pinned in one place below (SCORER_K1,
SCORER_B) so a parameter sweep only ever has one thing to vary, and so the
value being submitted is obvious at a glance rather than buried in a call.
"""
from typing import List, Optional, Tuple

from submission import bm25, custom_scorer
from submission.corpus_utils import iter_corpus
from submission.indexer import InvertedIndex

# BM25 parameters for the submitted run, from the grid search in
# scripts/sweep_bm25.py over the 50 released dev topics (assignment Section 8).
#
# Re-swept after every tokeniser change, which is not optional. Stopwords and
# then stemming each shifted avgdl and the vocabulary, and b normalises against
# avgdl: measured at the previous optimum, each change looked like a regression
# when it was only ever the parameters being stale.
#
# The optimum moved a long way as the tokeniser improved:
#   raw text          k1=3.55  b=0.575   nDCG@10 0.6241
#   + stopwords       k1=2.85  b=0.475   nDCG@10 0.6307
#   + Porter stems    k1=2.00  b=0.600   nDCG@10 0.6725
# k1 falling from 3.55 towards the textbook range is the interesting part. A
# high k1 weakens term-frequency saturation, which was compensating for a
# tokeniser that split "coronavirus" and "coronaviruses" into separate terms and
# so undercounted how often a document really discussed the topic. With stemming
# folding those together the counts are honest, and the compensation is no
# longer wanted.
#
# These are the centre of the best-scoring neighbourhood rather than the single
# best cell. Over 50 topics the standard error on mean nDCG@10 is +/-0.036, and
# 137 of 237 settings sit within one standard error of the peak, so the peak
# cell is not meaningfully better than its neighbours - just luckier on these
# particular topics. A central choice should hold up better on the held-out
# topics, which is the point of tuning on dev at all.
SCORER_K1 = 2.0
SCORER_B = 0.6

# ---------------------------------------------------------------------------
# Module-level state. load_index() populates this; retrieve() reads it.
# build_index() runs in a SEPARATE process and cannot rely on this state
# surviving into load_index()/retrieve() — anything needed at query time
# must be written to index_dir in build_index() and read back in
# load_index().
# ---------------------------------------------------------------------------
_INDEX: Optional[InvertedIndex] = None


def build_index(corpus_path: str, index_dir: str) -> None:
    """Build the inverted index over `corpus_path` and write it to `index_dir`.

    Runs once, in its own process, before load_index() ever runs. All the heavy
    one-time work — tokenising the corpus, building postings, collection
    statistics — happens here so it is not charged against per-query latency.
    Whatever is not written to `index_dir` does not exist as far as load_index()
    is concerned.

    The corpus is streamed, not materialised: indexer.build() walks it once,
    and each document's text is garbage the moment its postings are counted.
    A list would hold the full collection as live Python strings — ~200MB on
    the assignment corpus — through the entire build, on a grading box with
    8GB for everything.
    """
    index = InvertedIndex()
    index.build(iter_corpus(corpus_path))
    index.save(index_dir)


def load_index(index_dir: str) -> None:
    """Reconstruct the index from `index_dir` and prime the scorers.

    Runs once, in a fresh process, before any retrieve() call. The scorer caches
    built here (IDF, document length norms) are derived from the index rather
    than read from disk: recomputing them costs a fraction of a second, where
    persisting them would count against the index-size score.
    """
    global _INDEX
    _INDEX = InvertedIndex.load(index_dir)
    custom_scorer.build(_INDEX)
    # Pre-pay the one per-parameter cost (the O(N) length-norm build) here,
    # where it lands in load time, instead of inside the first retrieve(),
    # where it lands in max query latency.
    bm25.warm(SCORER_K1, SCORER_B)


def retrieve(query: str, k: int = 10) -> List[Tuple[str, float]]:
    """Return up to k (doc_id, score) pairs for `query`, best first."""
    if _INDEX is None:
        raise RuntimeError(
            "retrieve() called before load_index(); the harness always "
            "calls build_index(corpus_path, index_dir) and then "
            "load_index(index_dir) — in that order, in two separate "
            "processes — before any retrieve() calls. If you're testing "
            "manually, do the same."
        )

    return custom_scorer.score(query, k, k1=SCORER_K1, b=SCORER_B)
