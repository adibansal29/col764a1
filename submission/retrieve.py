"""
submission/retrieve.py — THE REQUIRED COMPETITION ENTRYPOINT.

The grading harness only ever imports and calls the three functions below.
Their names and signatures are fixed by the assignment (Section 5 of the
assignment spec, "Submission Interface & Conformance Checking") — do not
rename them, change their signatures, or move them out of this file.

    build_index(corpus_path: str, index_dir: str) -> None
        Called once, in its own process, with the path to a corpus.jsonl
        file (see data/README.md) and a directory to write your index
        into. Build whatever index and statistics you need, and WRITE
        THEM TO index_dir. The harness runs build_index() and
        load_index()/retrieve() in two SEPARATE processes on purpose (see
        harness/run_harness.py's module docstring) — nothing you only
        hold in memory here survives into load_index(). This call is
        timed as your "index build time" efficiency metric. The harness
        also measures the on-disk byte size of index_dir once this
        returns — that's your "index size" score (assignment Section 7),
        so write only what retrieve() actually needs, and consider
        compressing it.

    load_index(index_dir: str) -> None
        Called once, in a fresh process, before any retrieve() calls.
        Reconstruct everything retrieve() needs by reading index_dir —
        and only index_dir; there is no leftover state from
        build_index() to fall back on. Timed as your "index load time".

    retrieve(query: str, k: int = 10) -> List[Tuple[str, float]]
        Called once per query, only after load_index() has run in the
        same process. Return up to k (doc_id, score) pairs, sorted by
        score descending (highest score = most relevant). This is exactly
        the ranking the harness scores with nDCG@10 / MAP@10. doc_id values
        must be ones that appeared in the corpus passed to build_index().
"""
from typing import List, Optional, Tuple

from submission import bm25, custom_scorer
from submission.corpus_utils import iter_corpus
from submission.indexer import InvertedIndex

# TODO(you): once implemented, import and use your real scorers, e.g.:
# from submission import bm25, boolean_vsm, custom_scorer
# from submission.indexer import InvertedIndex

# From scripts/sweep_bm25.py on the dev topics. Re-swept after each tokeniser
# change -- stopwords and stemming both move avgdl, and b normalises against it,
# so at the old optimum a good change looks like a regression.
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
    """Load the corpus, build whatever index structures you need, and
    write everything retrieve() will need into `index_dir`.

    Runs once, in its own process, before load_index() ever runs. Heavy
    one-time work — tokenising the whole corpus, building postings lists,
    computing collection statistics — belongs here, not in retrieve(), so
    it doesn't get charged against your per-query latency. Whatever you
    don't write to `index_dir` here does not exist as far as load_index()
    is concerned.
    """
    # TODO(you): build your real inverted index / term statistics here, e.g.:
    #
    #   from submission.indexer import InvertedIndex
    #   index = InvertedIndex()
    #   index.build(corpus)
    #   index.save(index_dir)          # <- persist it (see indexer.py)
    #
    # The trivial baseline below only persists doc_id order, which is all
    # `_baseline_retrieve` needs.
    #
    # Streamed rather than loaded into a list: the corpus is only walked once
    # and each document's text is dead once its postings are counted.
    index = InvertedIndex()
    index.build(iter_corpus(corpus_path))
    index.save(index_dir)


def load_index(index_dir: str) -> None:
    """Reconstruct everything retrieve() needs, reading only from
    `index_dir`. Runs once, in a fresh process, before any retrieve()
    calls — there is no leftover state from build_index() to rely on.
    """
    global _INDEX

    # TODO(you): load your real index here, e.g.:
    #
    #   from submission.indexer import InvertedIndex
    #   index = InvertedIndex.load(index_dir)
    #   bm25.build(index)
    #   boolean_vsm.build(index)
    #
    # and store it in a module-level variable so retrieve() can use it.
    _INDEX = InvertedIndex.load(index_dir)
    custom_scorer.build(_INDEX)
    # Build the length norms now so the first query doesn't pay for them.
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

    # TODO(you): replace this with a real scorer, e.g.:
    #   return bm25.score(query, k, k1=1.2, b=0.75)
    return custom_scorer.score(query, k, k1=SCORER_K1, b=SCORER_B)


# ---------------------------------------------------------------------------
# Trivial reference baseline — DO NOT submit this as your final entry.
# Ignores the query and returns the first k documents in the order
# build_index() persisted them, with a dummy descending score. Enough to
# exercise the full harness, including real disk persistence across a
# fresh process; metrics against it will legitimately be close to zero.
# ---------------------------------------------------------------------------
