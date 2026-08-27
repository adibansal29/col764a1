"""
submission/custom_scorer.py — optional combined/custom scorer.

Not required, but this is explicitly called out in the assignment
(Section 4.1) as "where separation in the leaderboard tends to happen":
any linear or non-linear combination of your Boolean/VSM and BM25
signals, additional features (e.g. proximity/bigram overlap), or your
own heuristic.

If you use this, wire it in from submission/retrieve.py's retrieve()
instead of calling a single scorer directly, and describe what you did
and why in your report (Section 7, "one-paragraph description of your
final competition entry").
"""
from collections import Counter, defaultdict
from operator import itemgetter
from heapq import nlargest
from typing import Dict, List, Mapping, Optional, Tuple

from submission import bm25, forward_index
from submission.forward_index import ForwardIndex
from submission.indexer import InvertedIndex, tokenize

# From scripts/sweep_rm3.py at k1=2.0, b=0.6. fb_docs=40 is well above the usual
# 10 -- nDCG@10 was still climbing at 30 -- which works here because with ~490
# relevant documents per topic the top 40 are still mostly on-topic.
FB_DOCS = 40
FB_TERMS = 30
LAMBDA = 0.4

_index: Optional[InvertedIndex] = None
_forward: Optional[ForwardIndex] = None


def build(index: InvertedIndex) -> None:
    """Called from retrieve.load_index(), not retrieve.build_index() — the
    harness runs those two in separate processes. Anything this needs at
    query time either comes from the loaded InvertedIndex or must have
    been written to index_dir by InvertedIndex.save() (which then counts
    toward your index-size score)."""
    global _index, _forward
    _index = index
    bm25.build(index)
    _forward = (ForwardIndex.from_inverted(index, decoded=bm25.flat_postings())
                if forward_index.available() else None)


def relevance_model(query: str, k1: float, b: float,
                    fb_docs: int = FB_DOCS,
                    fb_terms: int = FB_TERMS) -> Optional[Dict[str, float]]:
    """Term distribution estimated from the top documents, or None if there's
    nothing usable to estimate from."""
    if _forward is None:
        return None

    query_weights = Counter(tokenize(query))
    if not query_weights:
        return None

    feedback = bm25.top_doc_ints(query_weights, fb_docs, k1, b)
    if not feedback:
        return None
    total_score = sum(score for _, score in feedback)
    if total_score <= 0.0:
        return None

    doc_lengths = _index.doc_lengths
    model: Dict[int, float] = defaultdict(float)
    for doc_int, score in feedback:
        length = doc_lengths[doc_int]
        if not length:
            continue
        doc_weight = score / total_score
        term_ids, term_freqs = _forward.terms(doc_int)
        # tolist() once rather than unboxing per access.
        for term_id, tf in zip(term_ids.tolist(), term_freqs.tolist()):
            model[term_id] += doc_weight * tf / length

    if not model:
        return None

    top_terms = nlargest(fb_terms, model.items(), key=itemgetter(1))
    mass = sum(weight for _, weight in top_terms)
    if mass <= 0.0:
        return None

    vocabulary = _index.vocabulary
    return {vocabulary[term_id]: weight / mass for term_id, weight in top_terms}


def interpolate(query_weights: Mapping[str, float],
                expansion: Mapping[str, float],
                lam: float) -> Dict[str, float]:
    """lam * P(w|Q) + (1 - lam) * P(w|R).

    Separate from score() so a sweep over lam can reuse one relevance model --
    the model doesn't depend on lam.
    """
    query_mass = sum(query_weights.values())
    weights: Dict[str, float] = {
        term: lam * count / query_mass for term, count in query_weights.items()
    }
    for term, weight in expansion.items():
        weights[term] = weights.get(term, 0.0) + (1.0 - lam) * weight
    return weights


def score(query: str, k: int,
          k1: float = 1.2, b: float = 0.75,
          fb_docs: int = FB_DOCS,
          fb_terms: int = FB_TERMS,
          lam: float = LAMBDA) -> List[Tuple[str, float]]:
    """Return up to k (doc_id, score) pairs for `query`, ranked by your
    own combined/custom scoring function, highest score first."""
    query_weights = Counter(tokenize(query))
    if not query_weights or k <= 0:
        return []

    if lam >= 1.0 or _forward is None:
        return bm25.score_weighted(query_weights, k, k1, b)

    expansion = relevance_model(query, k1, b, fb_docs, fb_terms)
    if not expansion:
        return bm25.score_weighted(query_weights, k, k1, b)

    return bm25.score_weighted(interpolate(query_weights, expansion, lam), k, k1, b)
