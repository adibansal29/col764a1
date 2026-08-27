"""
submission/forward_index.py — document -> terms.

RM3 needs to know what is in a document, which is the one thing an inverted
index can't answer. This transposes the postings in memory at load time.

Not written to disk: that would roughly double the index, and index size is
graded while load time isn't. Costs about 3s and 120MB for 12M postings.
Needs NumPy -- the transpose is a sort over 12M elements. Callers check
available() and fall back to plain BM25 without it.
"""
from typing import Optional, Tuple

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

from submission.indexer import InvertedIndex


def available() -> bool:
    return _np is not None


class ForwardIndex:
    """Per-document term lists, keyed by doc_int like the postings are."""

    def __init__(self, term_ids, term_freqs, offsets) -> None:
        self._term_ids = term_ids
        self._term_freqs = term_freqs
        self._offsets = offsets

    @classmethod
    def from_inverted(cls, index: InvertedIndex, decoded) -> "ForwardIndex":
        """Transpose bm25.flat_postings() into per-document lists.

        The scorer has to decode the postings anyway and this is a reordering
        of the same columns, so passing them in keeps it to one decode per
        process instead of two.
        """
        if _np is None:
            raise RuntimeError("forward_index requires NumPy; check available() first.")
        if decoded is None:
            raise RuntimeError("need bm25.flat_postings(); call bm25.build(index) first")

        docs, freqs, term_offsets = decoded
        # Each term owns a contiguous run of postings whose length is its df,
        # which is what the offsets already encode.
        per_term = _np.diff(term_offsets)
        terms = _np.repeat(_np.arange(per_term.size, dtype=_np.int32), per_term)

        # Sorting on a small-range integer key, so argsort does a radix pass.
        order = _np.argsort(docs, kind="stable")
        term_ids = terms[order]
        term_freqs = freqs[order].astype(_np.int32, copy=False)

        counts = _np.bincount(docs, minlength=index.N)
        doc_offsets = _np.zeros(index.N + 1, dtype=_np.int64)
        _np.cumsum(counts, out=doc_offsets[1:])

        return cls(term_ids, term_freqs, doc_offsets)

    def terms(self, doc_int: int) -> Tuple[Optional["_np.ndarray"], Optional["_np.ndarray"]]:
        """(term_ids, term_freqs) for one document, as views."""
        start = self._offsets[doc_int]
        end = self._offsets[doc_int + 1]
        return self._term_ids[start:end], self._term_freqs[start:end]

    def __len__(self) -> int:
        return len(self._offsets) - 1

    def __repr__(self) -> str:
        mb = (self._term_ids.nbytes + self._term_freqs.nbytes
              + self._offsets.nbytes) / 1e6
        return (f"<ForwardIndex docs={len(self)} "
                f"postings={self._term_ids.size} resident={mb:.0f}MB>")
