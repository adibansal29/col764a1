"""
submission/boolean_vsm.py — Boolean retrieval + vector-space ranking.

Required component (assignment Section 4.1): "supports conjunctive/
disjunctive Boolean queries and a cosine-similarity vector-space ranking
with a TF-IDF weighting scheme of your choice."

Two independent pieces to implement:

1. Boolean retrieval: given a query, treat it as an AND (conjunctive) or
   OR (disjunctive) combination of terms and return the matching document
   set — no ranking, just set membership. Useful as a fast candidate
   filter and as a sanity check ("does my index even find the right
   documents for this query?").

2. Vector-space ranking: represent the query and each candidate document
   as TF-IDF weighted vectors and rank by cosine similarity. A standard
   TF-IDF weight for term t in document d:

       w(t, d) = tf(t, d) * log( N / df(t) )

   (log base is your choice — just be consistent), and cosine similarity
   between query vector q and document vector d:

       sim(q, d) = (q . d) / (||q|| * ||d||)

Both pieces should read from the same InvertedIndex you build in
indexer.py.
"""
import math
from array import array
from collections import Counter
from heapq import nlargest
from typing import Dict, List, Optional, Sequence, Tuple

from submission.indexer import InvertedIndex, tokenize

try:
    import numpy as _np
except ImportError:
    _np = None

_DTYPE = {1: "uint8", 2: "uint16", 4: "uint32"} if _np else {}

_index: Optional[InvertedIndex] = None
_idf: Dict[str, float] = {}
_doc_norms: Optional[Sequence[float]] = None


def build(index: InvertedIndex) -> None:
    """Optional: precompute anything VSM-specific (e.g. document vector
    norms) from the InvertedIndex built in indexer.py.

    Call this from retrieve.load_index(), not retrieve.build_index() —
    the harness runs those two in separate processes, so any cache this
    creates only needs to exist in the process that also calls
    retrieve(). If you want a precomputed cache to persist across the
    build/load boundary too, write it out via InvertedIndex.save() instead
    (it then counts toward your index-size score) and rebuild the cache
    here from the loaded index."""
    global _index, _idf, _doc_norms
    _index = index
    _idf = {}
    _doc_norms = None


def _require_index() -> InvertedIndex:
    if _index is None:
        raise RuntimeError(
            "boolean_vsm.build(index) must run before searching or scoring."
        )
    return _index


def idf(term: str) -> float:
    value = _idf.get(term)
    if value is None:
        df = _index.document_frequency(term)
        value = math.log(_index.N / df) if df else 0.0
        _idf[term] = value
    return value


def boolean_search(query: str, mode: str = "and") -> List[str]:
    """Return the (unranked) list of doc_ids matching `query`, treating it
    as a conjunction (`mode="and"`) or disjunction (`mode="or"`) of its
    terms."""
    index = _require_index()
    mode = mode.lower()
    if mode not in ("and", "or"):
        raise ValueError(f"mode must be 'and' or 'or', got {mode!r}")

    terms = set(tokenize(query))
    if not terms:
        return []

    if mode == "and":
        ordered = sorted(terms, key=index.document_frequency)
        if index.document_frequency(ordered[0]) == 0:
            return []
        matches = set(index.doc_ints(ordered[0]))
        for term in ordered[1:]:
            matches.intersection_update(index.doc_ints(term))
            if not matches:
                return []
    else:
        matches = set()
        for term in terms:
            matches.update(index.doc_ints(term))

    doc_ids = index.doc_ids
    return [doc_ids[doc_int] for doc_int in sorted(matches)]


def precompute_norms() -> None:
    _document_norms()


def _document_norms() -> Sequence[float]:
    global _doc_norms
    if _doc_norms is not None:
        return _doc_norms

    index = _require_index()
    if _np is not None:
        squares = _np.zeros(index.N, dtype=_np.float64)
        for term in index.vocabulary:
            weight = idf(term)
            if weight == 0.0:
                continue
            gap_bytes, gap_width, tf_bytes, tf_width = index.postings_raw(term)
            doc_ints = _np.cumsum(_np.frombuffer(gap_bytes, dtype=_DTYPE[gap_width]), dtype=_np.intp)
            tfs = _np.frombuffer(tf_bytes, dtype=_DTYPE[tf_width]).astype(_np.float64)
            contribution = tfs * weight
            squares[doc_ints] += contribution * contribution
        norms = _np.sqrt(squares)
        norms[norms == 0.0] = 1.0
        _doc_norms = norms
    else:
        squares = [0.0] * index.N
        for term in index.vocabulary:
            weight = idf(term)
            if weight == 0.0:
                continue
            doc_ints, tfs = index.postings(term)
            for doc_int, tf in zip(doc_ints, tfs):
                contribution = tf * weight
                squares[doc_int] += contribution * contribution
        _doc_norms = array("d", [math.sqrt(s) if s > 0.0 else 1.0 for s in squares])

    return _doc_norms


def vsm_score(query: str, k: int) -> List[Tuple[str, float]]:
    """Return up to k (doc_id, score) pairs for `query`, ranked by
    TF-IDF cosine similarity, highest score first."""
    index = _require_index()
    if k <= 0 or index.N == 0:
        return []

    query_weights = {}
    for term, qtf in Counter(tokenize(query)).items():
        weight = idf(term)
        if weight != 0.0:
            query_weights[term] = qtf * weight
    if not query_weights:
        return []

    query_norm = math.sqrt(sum(w * w for w in query_weights.values()))
    norms = _document_norms()

    dots: Dict[int, float] = {}
    get_dot = dots.get
    for term, query_weight in query_weights.items():
        entry = index.postings(term)
        if entry is None:
            continue
        doc_ints, tfs = entry

        factor = query_weight * idf(term)
        for doc_int, tf in zip(doc_ints, tfs):
            contribution = factor * tf
            previous = get_dot(doc_int)
            dots[doc_int] = contribution if previous is None else previous + contribution

    if not dots:
        return []

    scores = {doc_int: dot / (query_norm * norms[doc_int])
              for doc_int, dot in dots.items() if dot > 0.0}
    if not scores:
        return []

    doc_ids = index.doc_ids
    top = nlargest(k, scores.items(), key=lambda pair: (pair[1], -pair[0]))
    return [(doc_ids[doc_int], value) for doc_int, value in top]
