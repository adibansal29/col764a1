"""
submission/custom_scorer.py — BM25 with RM3 pseudo-relevance feedback.

The optional combined scorer the assignment calls out (Section 4.1) as "where
separation in the leaderboard tends to happen".  This is the submitted entry;
retrieve() calls score() below rather than bm25.score() directly.

The problem being solved
------------------------
BM25 can only rank a document it can match, and matching is lexical.  The dev
topics are lay-language questions — "how does the coronavirus respond to changes
in the weather" — while the collection is scientific abstracts that discuss
seasonality, humidity and transmission dynamics without necessarily using the
word "weather" at all.  No amount of tuning k1 and b reaches a document that
shares no terms with the query; the toy set has a query (q5) where every
relevant document has zero term overlap, which is the same failure in miniature.

Query expansion attacks exactly that gap: use the documents BM25 *can* find to
learn what vocabulary this topic is written in, then ask again.

RM3
---
Relevance modelling (Lavrenko & Croft, 2001), in the interpolated form usually
labelled RM3:

  1. Retrieve with the original query and keep the top `fb_docs` documents.
  2. Estimate a relevance model over terms,

         P(w | R)  =  sum_d  P(d | Q) * P(w | d)

     with P(w | d) the maximum-likelihood estimate tf(w,d) / |d|, and P(d | Q)
     the document's share of the total retrieval score — a document BM25 was
     confident about speaks louder about what the topic sounds like.
  3. Keep the `fb_terms` heaviest terms and renormalise.
  4. Interpolate against the original query model, which is what distinguishes
     RM3 from plain RM1:

         P(w | Q') = lam * P(w | Q) + (1 - lam) * P(w | R)

     lam keeps the original terms anchored.  Pure expansion (lam = 0) drifts:
     the model happily wanders off toward whatever the feedback documents were
     mostly about, which is not always what was asked.
  5. Retrieve again with Q' as a weighted query.

Feedback is inherently a gamble — if the first ten documents are wrong, step 2
learns the wrong vocabulary and step 5 confidently retrieves more of it.  That
is why lam exists, why fb_docs is small, and why every path here that cannot
produce a sound expansion falls back to plain BM25 rather than guessing.

Cost
----
Two retrievals per query instead of one, and the second runs a query several
times longer, so this is the most expensive thing in the submission by some
margin.  It also needs a forward index, which is built once at load time and
never persisted — see submission/forward_index.py for why that trade is the
right way round given how the assignment scores index size against load time.

A collection-frequency discount on expansion terms (rank by contribution to KL
divergence against the collection, rather than by P(w|R) alone) was tried and
cross-validated: no change in ranking quality, roughly 20% less query latency.
Not shipped — an unmoved 70%-weighted metric isn't worth trading against a
±10%-weighted one, and the codebase is simpler with one term-selection rule
instead of two.

Two reformulations of the model itself — weighting feedback documents by score
contrast rather than by raw score share, and a document-frequency cap on which
terms may expand — were implemented, measured and rejected: both cost nDCG@10
on this collection, monotonically.  docs/EXPERIMENTS.md has the numbers and the
reasoning; scripts/eval_feedback_variants.py reproduces them.
"""
from collections import Counter, defaultdict
from operator import itemgetter
from heapq import nlargest
from typing import Dict, List, Mapping, Optional, Tuple

from submission import bm25, forward_index
from submission.forward_index import ForwardIndex
from submission.indexer import InvertedIndex, tokenize

# Tuned by scripts/sweep_rm3.py over the released dev topics, at k1=2.0 b=0.6.
#
# fb_docs=40 is far more feedback than the 10 these methods are usually run
# with, and the sweep had to extend its own range twice to find it: nDCG@10 was
# still climbing at 30. It flattens by 50 and falls away by 100, so this is a
# real interior optimum rather than a grid edge. The collection explains it —
# 171k abstracts on one subject, averaging about 1300 judged-relevant documents
# per topic, so the top 40 are still overwhelmingly on-topic where on a sparser
# collection they would not be.
FB_DOCS = 40
FB_TERMS = 30
LAMBDA = 0.4

_index: Optional[InvertedIndex] = None
_forward: Optional[ForwardIndex] = None


def build(index: InvertedIndex) -> None:
    """Bind the index and transpose it for feedback.

    Called from retrieve.load_index(), not retrieve.build_index(). The transpose
    happens here rather than on the first query on purpose: it costs a few
    seconds, and load time is measured separately from per-query latency, so
    paying it once up front keeps it out of the first query's cost.

    Without NumPy there is no forward index and therefore no feedback; score()
    degrades to plain BM25 rather than failing.
    """
    global _index, _forward
    _index = index
    bm25.build(index)
    # Hand the transpose the postings bm25.build() just decoded — the forward
    # index is a reordering of the same columns, not a second decode.
    _forward = (ForwardIndex.from_inverted(index, decoded=bm25.flat_postings())
                if forward_index.available() else None)


def relevance_model(query: str, k1: float, b: float,
                    fb_docs: int = FB_DOCS,
                    fb_terms: int = FB_TERMS) -> Optional[Dict[str, float]]:
    """The RM1 term distribution estimated from `query`'s top documents, or None
    if no usable feedback set came back."""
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
        # tolist() rather than iterating the arrays: these are a few dozen to a
        # few thousand elements and unboxing them once beats doing it per access.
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
    """The RM3 interpolation, lam * P(w|Q) + (1 - lam) * P(w|R).

    Both halves arrive as probability distributions, so lam divides a fixed unit
    of weight between them and stays comparable across queries of different
    lengths.  Split out from score() because a parameter sweep varying only lam
    can reuse one relevance model across every value of it — the model does not
    depend on lam.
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
    """Return up to k (doc_id, score) pairs for `query`, ranked by BM25 over an
    RM3-expanded query.

    lam = 1.0 is exactly plain BM25, and is the fallback whenever expansion is
    unavailable or produced nothing usable.
    """
    query_weights = Counter(tokenize(query))
    if not query_weights or k <= 0:
        return []

    if lam >= 1.0 or _forward is None:
        return bm25.score_weighted(query_weights, k, k1, b)

    expansion = relevance_model(query, k1, b, fb_docs, fb_terms)
    if not expansion:
        return bm25.score_weighted(query_weights, k, k1, b)

    return bm25.score_weighted(interpolate(query_weights, expansion, lam), k, k1, b)
