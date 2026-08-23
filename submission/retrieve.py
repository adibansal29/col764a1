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

from submission import bm25
from submission.corpus_utils import load_corpus
from submission.indexer import InvertedIndex

# BM25 parameters for the submitted run, from the grid search in
# scripts/sweep_bm25.py over the 50 released dev topics (assignment Section 8).
#
# k1 well above the textbook 1.2-2.0 is not a typo. TREC-COVID is scientific
# abstracts, where a term repeated through a paper genuinely signals what the
# paper is about, so the usual saturation is too aggressive here; nDCG@10 climbs
# steadily to about k1=3.4 and only then flattens. The sweep had to widen its
# own k1 ceiling twice before the optimum stopped sitting on the boundary.
#
# These are the centre of the best-scoring neighbourhood rather than the single
# best cell. Over 50 topics the standard error on mean nDCG@10 is +/-0.037, and
# 158 of 325 settings sit within one standard error of the peak, so the peak
# cell is not meaningfully better than its neighbours — just luckier on these
# particular topics. A central choice should hold up better on the held-out
# topics, which is the point of tuning on dev at all.
SCORER_K1 = 3.55
SCORER_B = 0.575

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
    """
    index = InvertedIndex()
    index.build(load_corpus(corpus_path))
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
    bm25.build(_INDEX)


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

    return bm25.score(query, k, k1=SCORER_K1, b=SCORER_B)
