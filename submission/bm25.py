"""
submission/bm25.py — Okapi BM25 ranking.

Required component (assignment Section 4.1): "a BM25 implementation with
tunable k1 and b."  See the assignment background (Section 3) for the
Robertson & Walker / Robertson & Zaragoza references this is based on.

BM25 score for a query Q = q1...qn against document D:

    score(D, Q) = sum_i  IDF(qi) * ( tf(qi, D) * (k1 + 1) )
                                   / ( tf(qi, D) + k1 * (1 - b + b * |D| / avgdl) )

with the +1-smoothed Robertson-Sparck Jones IDF, which stays non-negative even
for a term occurring in more than half the collection:

    IDF(qi) = ln( (N - df(qi) + 0.5) / (df(qi) + 0.5) + 1 )

k1 (typically 1.2-2.0) controls term-frequency saturation; b (in [0, 1])
controls document-length normalisation.  Both stay parameters all the way down
— nothing here bakes in a value — because the report needs a sweep over them
(assignment Section 8).

Shape of the implementation
---------------------------
`build()` runs once per process, from retrieve.load_index(); `score()` runs once
per query.  Anything depending only on the index therefore belongs in the
former, and the interesting case is the length-normalisation denominator:

    k1 * (1 - b + b * |D| / avgdl)

That is a per-document constant once k1 and b are fixed — no query term appears
in it — so it is computed once across all N documents and cached, keyed on
(k1, b).  The inner loop then costs one array index where it would otherwise
pay a divide, two adds and two multiplies on every posting.  Keying the cache
on the parameters rather than computing it in build() is what keeps a k1/b
sweep cheap: each setting pays for one recompute and amortises it over every
query scored under that setting.

There are two scoring paths, and they compute the same thing.  The NumPy one
accumulates into a dense array over all N documents and never drops into a
Python-level loop over postings; the fallback accumulates into a dict keyed by
doc_int, touching only documents that contain a query term.  Measured on the
50 TREC-COVID dev topics, which average ~480k postings a query: 8.1 ms against
118 ms, same top-10, zero difference in the scores themselves.  The dict path
sounds like it should win — it visits fewer documents — but it pays Python
interpreter overhead on every posting, and at this corpus size that dominates
the cost of zeroing and scanning 171k float64 slots in C.

NumPy is optional rather than assumed.  The assignment permits it (Section 4.1,
"numerical libraries (NumPy) are fine") and it is declared in requirements.txt,
but an ImportError here would be a zero rather than a slow run, so the fallback
stays wired up and tested.
"""
import math
from array import array
from collections import Counter
from heapq import nlargest
from typing import Dict, List, Mapping, Optional, Tuple

from submission.indexer import InvertedIndex, tokenize

try:
    import numpy as _np
except ImportError:  # pragma: no cover - exercised only where NumPy is absent
    _np = None

# Postings are stored as 1-, 2- or 4-byte unsigned ints (see indexer.py).
_DTYPE = {1: "uint8", 2: "uint16", 4: "uint32"} if _np else {}

_index: Optional[InvertedIndex] = None
_idf: Dict[str, float] = {}
_norms: Optional[array] = None
_norm_key: Optional[Tuple[float, float]] = None
_norms_np = None  # zero-copy NumPy view of _norms
_dense = None     # reusable accumulator, one slot per document


def _require_index() -> None:
    if _index is None:
        raise RuntimeError(
            "bm25.build(index) must run before scoring — retrieve.py does that "
            "from load_index()."
        )


def build(index: InvertedIndex) -> None:
    """Bind the index this module scores against.

    Called from retrieve.load_index(), not retrieve.build_index() — the harness
    runs those in separate processes, so the caches below only need to exist in
    the process that also answers queries.  Everything cached here derives from
    `index`, so none of it needs to reach disk or count against index size.
    """
    global _index, _idf, _norms, _norm_key, _norms_np, _dense
    _index = index
    _idf = {}
    _norms = None
    _norm_key = None
    _norms_np = None
    _dense = _np.zeros(index.N, dtype=_np.float64) if _np is not None else None


def idf(term: str) -> float:
    """Robertson-Sparck Jones IDF, memoised.

    Cached on demand rather than precomputed for the whole vocabulary: a query
    touches a handful of terms where the vocabulary runs to a few hundred
    thousand, and terms recur across the queries in a run.
    """
    value = _idf.get(term)
    if value is None:
        df = _index.document_frequency(term)
        value = math.log((_index.N - df + 0.5) / (df + 0.5) + 1.0)
        _idf[term] = value
    return value


def _length_norms(k1: float, b: float) -> array:
    """k1 * (1 - b + b * |D| / avgdl) for every document, cached per (k1, b)."""
    global _norms, _norm_key, _norms_np
    if _norm_key == (k1, b):
        return _norms

    avgdl = _index.avg_doc_len
    # Rearranged to one multiply-add per document.  avgdl is only ever zero for
    # a corpus with no tokens at all, in which case there is no length to
    # normalise by and the constant term carries the whole denominator.
    constant = k1 * (1.0 - b)
    per_token = (k1 * b / avgdl) if avgdl > 0 else 0.0
    _norms = array("d", [constant + per_token * dl for dl in _index.doc_lengths])
    _norm_key = (k1, b)
    _norms_np = _np.frombuffer(_norms, dtype=_np.float64) if _np is not None else None
    return _norms


def score_doc_ints(query: str, k1: float = 1.2, b: float = 0.75) -> Dict[int, float]:
    """BM25 scores keyed by doc_int, for every document matching any query term.

    Split out from score() so a combined scorer can blend these against another
    signal before the top-k cut, rather than round-tripping through doc_id
    strings and back.
    """
    return weighted_doc_ints(Counter(tokenize(query)), k1, b)


def weighted_doc_ints(weights: Mapping[str, float],
                      k1: float = 1.2, b: float = 0.75) -> Dict[int, float]:
    """As score_doc_ints, but over an explicit {term: weight} query.

    A plain query is the special case where the weights are the term counts —
    which is what the sum over q1..qn in the BM25 formula amounts to. Relevance
    feedback (custom_scorer.py) supplies real-valued weights instead.
    """
    _require_index()
    scores: Dict[int, float] = {}
    if _index.N == 0 or not weights:
        return scores

    norms = _length_norms(k1, b)
    k1_plus_1 = k1 + 1.0
    postings_for = _index.postings
    get_score = scores.get

    for term, weight in weights.items():
        entry = postings_for(term)
        if entry is None:
            continue
        doc_ints, tfs = entry
        factor = idf(term) * k1_plus_1 * weight
        for doc_int, tf in zip(doc_ints, tfs):
            contribution = factor * tf / (tf + norms[doc_int])
            previous = get_score(doc_int)
            scores[doc_int] = contribution if previous is None else previous + contribution

    return scores


def _weighted_dense(weights: Mapping[str, float], k1: float, b: float):
    """NumPy path: accumulate into a dense array over all documents.

    Returns None when no query term is in the index, which is not the same as
    every document scoring zero.
    """
    total = _dense
    total.fill(0.0)
    _length_norms(k1, b)
    norms = _norms_np
    k1_plus_1 = k1 + 1.0
    postings_raw = _index.postings_raw
    matched = False

    for term, weight in weights.items():
        raw = postings_raw(term)
        if raw is None:
            continue
        gap_bytes, gap_width, tf_bytes, tf_width = raw
        # Doc ids within one postings list are distinct, so this fancy-index add
        # cannot collide with itself and does not need the much slower
        # np.add.at; different terms are separate statements and accumulate.
        doc_ints = _np.cumsum(_np.frombuffer(gap_bytes, dtype=_DTYPE[gap_width]),
                              dtype=_np.intp)
        tfs = _np.frombuffer(tf_bytes, dtype=_DTYPE[tf_width]).astype(_np.float64)
        factor = idf(term) * k1_plus_1 * weight
        total[doc_ints] += factor * tfs / (tfs + norms[doc_ints])
        matched = True

    return total if matched else None


def _top_k_dense(total, k: int) -> List[Tuple[str, float]]:
    depth = min(k, total.size)
    candidates = _np.argpartition(total, -depth)[-depth:]
    # IDF is strictly positive under the +1 smoothing, so any document that
    # matched scores above zero, and anything still at zero is a slot a query
    # matching fewer than k documents never filled.
    candidates = candidates[total[candidates] > 0.0]
    if candidates.size == 0:
        return []

    # argpartition chooses arbitrarily between documents tied at the cut, so
    # take its k-th score only as a threshold and re-select everything at or
    # above it. Otherwise which of two equal-scoring documents survives to the
    # top k depends on partition internals rather than on anything defensible.
    # flatnonzero returns ascending indices, so the stable sort by descending
    # score leaves ties in ascending doc_int order.
    cut = total[candidates].min()
    candidates = _np.flatnonzero(total >= cut)
    candidates = candidates[_np.argsort(-total[candidates], kind="stable")][:k]
    doc_ids = _index.doc_ids
    return [(doc_ids[int(d)], float(total[d])) for d in candidates]


def _top_k_sparse(scores: Dict[int, float], k: int) -> List[Tuple[str, float]]:
    if not scores:
        return []
    # nlargest rather than a full sort: the dict routinely holds tens of
    # thousands of documents and only k survive. Ranking on (score, -doc_int)
    # rather than score alone settles ties at the cut the same way the NumPy
    # path does, so the two agree document for document.
    doc_ids = _index.doc_ids
    top = nlargest(k, scores.items(), key=lambda pair: (pair[1], -pair[0]))
    return [(doc_ids[doc_int], value) for doc_int, value in top]


def score_weighted(weights: Mapping[str, float], k: int,
                   k1: float = 1.2, b: float = 0.75) -> List[Tuple[str, float]]:
    """Rank by BM25 over an explicit {term: weight} query."""
    _require_index()
    if k <= 0 or _index.N == 0 or not weights:
        return []
    if _np is not None:
        total = _weighted_dense(weights, k1, b)
        return [] if total is None else _top_k_dense(total, k)
    return _top_k_sparse(weighted_doc_ints(weights, k1, b), k)


def top_doc_ints(weights: Mapping[str, float], k: int,
                 k1: float = 1.2, b: float = 0.75) -> List[Tuple[int, float]]:
    """The same ranking score_weighted() produces, but as (doc_int, score) and
    without the doc_id lookup.

    Relevance feedback wants the top documents in order to read them, not to
    report them, and doc_ints are what the forward index is keyed by.
    """
    _require_index()
    if k <= 0 or _index.N == 0 or not weights:
        return []
    if _np is not None:
        total = _weighted_dense(weights, k1, b)
        if total is None:
            return []
        depth = min(k, total.size)
        candidates = _np.argpartition(total, -depth)[-depth:]
        candidates = candidates[total[candidates] > 0.0]
        if candidates.size == 0:
            return []
        candidates = candidates[_np.argsort(-total[candidates], kind="stable")]
        return [(int(d), float(total[d])) for d in candidates]
    scores = weighted_doc_ints(weights, k1, b)
    return nlargest(k, scores.items(), key=lambda pair: (pair[1], -pair[0]))


def score(query: str, k: int, k1: float = 1.2, b: float = 0.75) -> List[Tuple[str, float]]:
    """Return up to k (doc_id, score) pairs for `query`, BM25-ranked, highest
    score first."""
    # Counter rather than the raw token list: a term repeated in the query
    # contributes once per occurrence to the sum over q1..qn, and folding that
    # count into the weight reaches the same answer while decoding the postings
    # list once instead of once per repeat.
    return score_weighted(Counter(tokenize(query)), k, k1, b)
