"""
submission/bm25.py — Okapi BM25 ranking.

Required component (assignment Section 4.1): "a BM25 implementation with
tunable k1 and b." See the assignment background (Section 3) for the
Robertson & Walker / Robertson & Zaragoza references this is based on.

BM25 score for a query Q = q1...qn against document D:

    score(D, Q) = sum_i  IDF(qi) * ( tf(qi, D) * (k1 + 1) )
                                   / ( tf(qi, D) + k1 * (1 - b + b * |D| / avgdl) )

A standard IDF variant (Robertson-Sparck Jones, +1-smoothed so it stays
non-negative even for terms occurring in more than half the corpus):

    IDF(qi) = ln( (N - df(qi) + 0.5) / (df(qi) + 0.5) + 1 )

where:
    N        = number of documents in the corpus
    df(qi)   = number of documents containing qi
    tf(qi,D) = term frequency of qi in D
    |D|      = length of D in tokens
    avgdl    = average document length across the corpus

k1 (typically 1.2-2.0) controls term-frequency saturation; b (in [0, 1])
controls document-length normalisation strength. Both must be exposed as
parameters, not hard-coded — you need to sweep them for your report
(assignment Section 8, "parameter search procedure for k1, b").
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

# Postings decoded once at build() into three flat arrays in vocabulary order:
# doc ints, term frequencies, and per-term offsets. The index stores gaps, so
# reading a list means a cumsum; doing it here instead of per query costs ~2s
# and ~200MB once, and makes every later retrieval a slice.
_flat_doc_ints = None   # intp[P], absolute doc ints, term-major
_flat_tfs = None        # float64[P], parallel to _flat_doc_ints
_flat_offsets = None    # int64[V + 1], term id -> slice bounds


def _require_index() -> None:
    if _index is None:
        raise RuntimeError(
            "bm25.build(index) must run before scoring — retrieve.py does that "
            "from load_index()."
        )


def build(index: InvertedIndex) -> None:
    """Optional: precompute anything BM25-specific (e.g. cached IDF values
    per term) from the InvertedIndex built in indexer.py.

    Call this from retrieve.load_index(), not retrieve.build_index() —
    the harness runs those two in separate processes, so any cache this
    creates only needs to exist in the process that also calls
    retrieve(). If you want a precomputed cache to persist across the
    build/load boundary too, write it out via InvertedIndex.save() instead
    (it then counts toward your index-size score) and rebuild the cache
    here from the loaded index."""
    global _index, _idf, _norms, _norm_key, _norms_np, _dense
    global _flat_doc_ints, _flat_tfs, _flat_offsets
    _index = index
    _idf = {}
    _norms = None
    _norm_key = None
    _norms_np = None
    _dense = _np.zeros(index.N, dtype=_np.float64) if _np is not None else None
    _flat_doc_ints = _flat_tfs = _flat_offsets = None
    if _np is not None:
        doc_parts = []
        tf_parts = []
        postings_raw = index.postings_raw
        for term in index.vocabulary:
            gap_bytes, gap_width, tf_bytes, tf_width = postings_raw(term)
            doc_parts.append(_np.cumsum(
                _np.frombuffer(gap_bytes, dtype=_DTYPE[gap_width]), dtype=_np.intp))
            tf_parts.append(_np.frombuffer(tf_bytes, dtype=_DTYPE[tf_width]))
        # An empty vocabulary still gets arrays, so callers never have to
        # distinguish "no NumPy" from "nothing indexed".
        _flat_doc_ints = (_np.concatenate(doc_parts) if doc_parts
                          else _np.empty(0, dtype=_np.intp))
        _flat_tfs = (_np.concatenate(tf_parts).astype(_np.float64) if tf_parts
                     else _np.empty(0, dtype=_np.float64))
        dfs = index.document_frequencies
        counts = (_np.frombuffer(dfs, dtype=_DTYPE[dfs.itemsize]) if len(dfs)
                  else _np.empty(0, dtype=_np.int64))
        _flat_offsets = _np.concatenate(
            ([0], _np.cumsum(counts, dtype=_np.int64)))


def flat_postings():
    """Decoded postings as (doc_ints, tfs, offsets), or None without NumPy.

    The forward index transposes exactly these, so sharing them avoids decoding
    12M postings twice.
    """
    if _flat_doc_ints is None:
        return None
    return _flat_doc_ints, _flat_tfs, _flat_offsets


def warm(k1: float, b: float) -> None:
    """Build the length norms for (k1, b) now.

    They are cached lazily otherwise, which makes the first query pay an O(N)
    cost no other query pays -- a visible max-latency outlier. load_index()
    knows which parameters retrieve() will use, so it can pay it up front.
    """
    _require_index()
    _length_norms(k1, b)


def idf(term: str) -> float:
    """Robertson-Sparck Jones IDF, memoised.

    On demand rather than precomputed: a query touches a handful of terms out
    of a few hundred thousand, and they recur across queries.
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



def weighted_doc_ints(weights: Mapping[str, float],
                      k1: float = 1.2, b: float = 0.75) -> Dict[int, float]:
    """BM25 scores keyed by doc_int, over a {term: weight} query.

    A plain query is the case where the weights are term counts, which is what
    the sum over q1..qn amounts to; feedback supplies real-valued weights.
    This is the no-NumPy accumulator.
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
    term_int = _index.term_int
    offsets = _flat_offsets
    flat_docs = _flat_doc_ints
    flat_tfs = _flat_tfs
    matched = False

    for term, weight in weights.items():
        tid = term_int(term)
        if tid < 0:
            continue
        # Postings were decoded once in build(), so a term's list is a slice.
        lo, hi = offsets[tid], offsets[tid + 1]
        doc_ints = flat_docs[lo:hi]
        tfs = flat_tfs[lo:hi]
        # Doc ids within one postings list are distinct, so this fancy-index add
        # cannot collide with itself and does not need the much slower
        # np.add.at; different terms are separate statements and accumulate.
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
    """Same ranking as score_weighted(), but as (doc_int, score).

    Feedback reads the top documents rather than reporting them, and doc_ints
    are what the forward index is keyed by.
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
    """Return up to k (doc_id, score) pairs for `query`, BM25-ranked,
    highest score first."""
    # Counter rather than the raw token list: a term repeated in the query
    # contributes once per occurrence to the sum over q1..qn, and folding that
    # count into the weight reaches the same answer while decoding the postings
    # list once instead of once per repeat.
    return score_weighted(Counter(tokenize(query)), k, k1, b)
