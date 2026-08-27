"""
submission/indexer.py — build your inverted index here.

This is one of the required components (assignment Section 4.1): you must
build the inverted index yourself, without an existing search/indexing
library (Lucene, Elasticsearch, Pyserini, Whoosh, etc.).

A `tokenize()` helper is provided below purely so that tokenization is
consistent across your Boolean/VSM and BM25 scorers —
feel free to replace it (e.g. add stemming or stopword removal), just make
sure every scorer that reads this index was built with the same tokenizer.

Everything else — the postings representation, what per-document and
collection statistics you track, whether you add positions for
proximity/phrase features — is your design decision. `InvertedIndex`
below sketches a minimal, obviously-sufficient shape; you do not have to
use it, but if you do, filling in `build()` and `document_frequency()` is
enough to support Boolean/VSM and BM25.

Persistence (assignment Section 4.1 / Section 7 "index size" scoring):
`build_index()` in retrieve.py runs in one process and `load_index()` runs
in a separate, later one — so whatever this index needs at query time must
round-trip through `save()`/`load()` below, not just live as Python
attributes. The on-disk byte size of what `save()` writes is graded
directly (smaller, relative to the class median, scores better), so a
compact postings encoding is worth more here than in most course
assignments — see the `save()` docstring for concrete starting points.
"""
import bz2
import json
import os
import re
import sys
import zlib
from array import array
from collections import Counter
from itertools import accumulate
from operator import sub as _sub
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from submission.porter import stem as porter_stem

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Function words, dropped at index time. A fixed list, not a df cutoff: on this
# corpus a df >= 30% cutoff would delete "covid" (33.8%), "19" (35.9%) and
# "results" (30.1%), because when every document is about one subject the
# commonest content words are the subject.
#
# Two departures from the usual English list, both from looking at the corpus:
# "i" stays (5.5% of docs, nearly all "phase I trials"), and single letters
# b/c/d/e/t stay (hepatitis B, vitamin D, T cell). "s" goes -- it is the tail
# of "patient's" after the tokeniser splits the apostrophe.
STOPWORDS = frozenset("""
a about above after again against ain all am an and any are aren as at
be because been before being below between both but by
can couldn
did didn do does doesn doing don down during
each few for from further
had hadn has hasn have haven having he her here hers herself him himself his
how
if in into is isn it its itself
just
ll
ma me mightn more most mustn my myself
needn no nor not now
of off on once only or other ought our ours ourselves out over own
re
same shan she should shouldn so some such
than that the their theirs them themselves then there these they this those
through to too
under until up
ve very
was wasn we were weren what when where which while who whom why will with won
would wouldn
you your yours yourself yourselves
""".split())

FORMAT_VERSION = 2  # 2: per-file codec (bz2 binary blobs, zlib term text)

# Bump when tokenize() changes, so a stale index on disk fails loudly instead
# of silently returning worse rankings.
#   1 lowercase alphanumeric  2 + stopwords removed  3 + Porter stemming
TOKENIZER_VERSION = 3

_ZLIB_TEXT = 9      # small, highly redundant blobs — worth the extra effort
_BZ2_LEVEL = 9

# Per-file codec, picked by measuring both. bz2 is smaller on the packed
# integer blobs (postings 17.6 -> 15.5 MB) and also faster to write; zlib wins
# on terms.bin, which is sorted text with shared prefixes. lzma is smaller
# again but takes 66s against bz2's 2.4s, which is not worth it when build
# time is scored.
_CODECS = {
    "postings.bin": "bz2",
    "docids.bin": "bz2",
    "doclen.bin": "bz2",
    "termstats.bin": "bz2",
    "terms.bin": "zlib",
}


def _compress(name: str, payload) -> bytes:
    if _CODECS[name] == "bz2":
        return bz2.compress(payload, _BZ2_LEVEL)
    return zlib.compress(payload, _ZLIB_TEXT)


def _decompress(name: str, payload: bytes) -> bytes:
    if _CODECS[name] == "bz2":
        return bz2.decompress(payload)
    return zlib.decompress(payload)


# ~19.5M tokens over ~165k distinct terms, so memoising turns 19.5M stem calls
# into 165k. Kept here rather than in porter.py: this is where the hot loop is
# and the algorithm stays a pure function. Unbounded, since a vocabulary is
# small and evicting would only mean recomputing.
_STEM_CACHE: Dict[str, str] = {}


def tokenize(text: str) -> List[str]:
    """Lowercase, alphanumeric-only tokenization."""
    # Bound locally; this runs tens of millions of times during a build.
    stopwords = STOPWORDS
    cache = _STEM_CACHE
    tokens = []
    for token in _TOKEN_RE.findall(text.lower()):
        if token in stopwords:
            continue
        stemmed = cache.get(token)
        if stemmed is None:
            stemmed = cache[token] = porter_stem(token)
        tokens.append(stemmed)
    return tokens


# 'I' is 4 bytes everywhere CPython runs in practice, but derive the codes
# rather than assume, and normalise to little-endian so an index built on one
# machine still reads on another.
_CODE_BY_WIDTH: Dict[int, str] = {}
for _c in ("B", "H", "I", "L", "Q"):
    _CODE_BY_WIDTH.setdefault(array(_c).itemsize, _c)
_U8, _U32 = _CODE_BY_WIDTH[1], _CODE_BY_WIDTH[4]

_LITTLE_ENDIAN = sys.byteorder == "little"


def _width_for(max_value: int) -> int:
    if max_value < 0x100:
        return 1
    if max_value < 0x10000:
        return 2
    return 4


def _pack(values: Sequence[int], width: int) -> bytes:
    a = array(_CODE_BY_WIDTH[width], values)
    if not _LITTLE_ENDIAN:
        a.byteswap()
    return a.tobytes()


def _unpack(raw, width: int) -> array:
    a = array(_CODE_BY_WIDTH[width])
    a.frombytes(raw)
    if not _LITTLE_ENDIAN:
        a.byteswap()
    return a


def _array_bytes(a: array) -> bytes:
    if not _LITTLE_ENDIAN:
        a = a[:]
        a.byteswap()
    return a.tobytes()


def _write(path: str, payload: bytes) -> None:
    with open(path, "wb") as f:
        f.write(payload)


def _read(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


class InvertedIndex:
    """A minimal inverted index skeleton. Extend the data structures here
    however your design needs (e.g. term positions for phrase/proximity
    scoring, a more compact postings representation for the efficiency
    bonus) — this is a starting point, not a fixed schema.
    """

    def __init__(self) -> None:
        self.N = 0
        self.total_tokens = 0
        self.avg_doc_len = 0.0
        self.doc_ids: List[str] = []
        self._terms: List[str] = []
        self._term_id: Dict[str, int] = {}
        self._df = array(_U32)
        self._widths = array(_U8)
        self._doc_len = array(_U32)
        self._offsets = array("Q", [0])
        self._postings = memoryview(b"")

    # -- construction ------------------------------------------------------

    def build(self, corpus: Iterable[Tuple[str, str]]) -> None:
        """corpus: list of (doc_id, text) pairs, e.g. from
        submission.corpus_utils.load_corpus().

        """
        postings, doc_ids, doc_lens, total_tokens = self._count(corpus)
        terms, df_values, width_values, buffer = self._encode(postings)

        self.doc_ids = doc_ids
        self.N = len(doc_ids)
        self.total_tokens = total_tokens
        self.avg_doc_len = total_tokens / self.N if self.N else 0.0
        self._terms = terms
        self._term_id = dict(zip(terms, range(len(terms))))
        self._df = array(_U32, df_values)
        self._widths = array(_U8, width_values)
        self._doc_len = array(
            _CODE_BY_WIDTH[_width_for(max(doc_lens, default=0))], doc_lens)
        self._postings = memoryview(buffer)
        self._rebuild_offsets()

    @staticmethod
    def _count(corpus):
        """Walk the corpus once, returning term -> [doc0, tf0, doc1, tf1, ...].

        Doc ids are absolute here; the gaps are taken in _encode().  Keeping a
        running previous-id in this loop would cost an extra index and store on
        every posting, and the encode pass has to walk each list anyway.
        """
        postings: Dict[str, List[int]] = {}
        doc_ids: List[str] = []
        doc_lens: List[int] = []
        seen = set()
        duplicates = 0
        total_tokens = 0
        get = postings.get

        for doc_id, text in corpus:
            if doc_id in seen:
                # Two documents under one id would let retrieve() return that id
                # twice, which the harness rejects outright. Keep the first.
                duplicates += 1
                continue
            if "\n" in doc_id:
                raise ValueError(
                    f"doc_id {doc_id!r} contains a newline, which the on-disk "
                    f"doc_id table uses as its separator."
                )
            seen.add(doc_id)
            doc_int = len(doc_ids)
            doc_ids.append(doc_id)

            tokens = tokenize(text)
            doc_lens.append(len(tokens))
            total_tokens += len(tokens)

            # Flat [doc, tf, doc, tf, ...] rather than a list of tuples: two
            # appends of a small int beat allocating a tuple per posting.
            for term, tf in Counter(tokens).items():
                p = get(term)
                if p is None:
                    postings[term] = [doc_int, tf]
                else:
                    p.append(doc_int)
                    p.append(tf)

        if duplicates:
            print(f"indexer: skipped {duplicates} document(s) with a repeated "
                  f"doc_id", file=sys.stderr)
        return postings, doc_ids, doc_lens, total_tokens

    @staticmethod
    def _encode(postings):
        """Pack the postings into one buffer, returning it with the per-term
        document frequencies and widths that index into it."""
        # Sorted, not insertion order: the build is graded on being
        # deterministic, and neighbouring terms share prefixes so the term file
        # compresses better.
        terms = sorted(postings)
        df_values: List[int] = []
        width_values: List[int] = []
        chunks: List[bytes] = []

        for term in terms:
            # pop() as we go so each list is freed here rather than all at the
            # end, which noticeably lowers peak memory on the full corpus.
            p = postings.pop(term)
            docs = p[0::2]
            tfs = p[1::2]
            # Doc ids arrive ascending, so keep the first and store the rest as
            # gaps. This is what puts a frequent term at one byte per posting.
            gaps = [docs[0], *map(_sub, docs[1:], docs[:-1])]
            wd = _width_for(max(gaps))
            wt = _width_for(max(tfs))
            df_values.append(len(tfs))
            width_values.append((wd << 4) | wt)
            chunks.append(_pack(gaps, wd))
            chunks.append(_pack(tfs, wt))

        return terms, df_values, width_values, b"".join(chunks)

    def _rebuild_offsets(self) -> None:
        self._offsets = array(
            "Q",
            accumulate(
                (df * ((w >> 4) + (w & 0xF)) for df, w in zip(self._df, self._widths)),
                initial=0,
            ),
        )

    # -- lookup ------------------------------------------------------------

    def document_frequency(self, term: str) -> int:
        """Number of documents containing `term` at least once.

        """
        tid = self._term_id.get(term)
        return self._df[tid] if tid is not None else 0

    def postings_raw(self, term: str) -> Optional[Tuple[memoryview, int, memoryview, int]]:
        """Still-encoded postings for `term`: (gaps, gap_width, tfs, tf_width),
        or None if the term is not in the index.

        Both memoryviews hold little-endian unsigned integers of the stated byte
        width, and doc ids are the running sum of `gaps`.  This exists for
        callers that decode a whole block at once — NumPy reads straight out of
        these via frombuffer() with no copy — where postings() below hands back
        the decoded form everything else wants.
        """
        tid = self._term_id.get(term)
        if tid is None:
            return None
        df = self._df[tid]
        w = self._widths[tid]
        wd = w >> 4
        wt = w & 0xF
        start = self._offsets[tid]
        mid = start + df * wd
        buf = self._postings
        return buf[start:mid], wd, buf[mid:mid + df * wt], wt

    def postings(self, term: str) -> Optional[Tuple[Iterator[int], Sequence[int]]]:
        """Return (doc_ints, term_freqs) for `term`, or None if it is not in the
        index.

        The two are parallel and in ascending doc_int order, so callers zip
        them.  doc_ints is a running-sum iterator over the stored gaps and is
        single-use; wrap it in list() or set() if you need it more than once.
        """
        raw = self.postings_raw(term)
        if raw is None:
            return None
        gap_bytes, wd, tf_bytes, wt = raw
        return accumulate(_unpack(gap_bytes, wd)), _unpack(tf_bytes, wt)

    def doc_ints(self, term: str) -> List[int]:
        """Ascending doc_ints of the documents containing `term`, empty if it is
        not in the index.

        Boolean retrieval only cares about membership, so this skips decoding
        the term-frequency block that postings() also hands back.
        """
        raw = self.postings_raw(term)
        if raw is None:
            return []
        gap_bytes, wd, _tf_bytes, _wt = raw
        return list(accumulate(_unpack(gap_bytes, wd)))

    @property
    def doc_lengths(self) -> Sequence[int]:
        """Document lengths indexed by doc_int.  Bind it once and index it; the
        scorers all sit in loops where an attribute lookup per posting would
        show up."""
        return self._doc_len

    @property
    def document_frequencies(self) -> Sequence[int]:
        """Document frequency per term, indexed by term id (the term's position
        in `vocabulary`).  The by-id counterpart of document_frequency(), for
        callers that want the whole column rather than one lookup: df is also
        each term's postings count, so a running sum over this is where every
        term's postings start."""
        return self._df

    def term_int(self, term: str) -> int:
        """Position of `term` in `vocabulary`, or -1 if it is not indexed.

        `term` is an indexed term (already stemmed, never a stopword), same as
        document_frequency().  The integer is the key into every by-id array
        this class exposes, so callers that keep parallel per-term state can
        translate once and index thereafter."""
        tid = self._term_id.get(term)
        return -1 if tid is None else tid

    @property
    def num_terms(self) -> int:
        return len(self._terms)

    @property
    def vocabulary(self) -> Sequence[str]:
        return self._terms

    def __repr__(self) -> str:
        return (
            f"<InvertedIndex docs={self.N} terms={self.num_terms} "
            f"postings={len(self._postings)}B avgdl={self.avg_doc_len:.1f}>"
        )

    # -- persistence -------------------------------------------------------

    def save(self, index_dir: str) -> None:
        """Persist everything document_frequency() / your scorers need to
        `index_dir`, so `load()` can reconstruct this object in a fresh
        process with no memory of `build()` ever having run. Called from
        retrieve.build_index().

        The on-disk byte size of whatever you write here is graded
        directly (assignment Section 7, "index size", relative to the
        class median) — some starting points, roughly in order of effort:
          - json/pickle-dump self.postings etc. directly (works, but
            verbose: repeats every doc_id string per posting).
          - drop self.doc_text if your scorers don't need raw text at
            query time (BM25/VSM only need term-frequency and length
            statistics, not the original documents).
          - delta-encode each postings list's doc-ids (sorted ascending,
            store gaps instead of absolute ids) and varint/byte-pack them,
            instead of a naive JSON list of integers.

        """
        os.makedirs(index_dir, exist_ok=True)

        def path(name: str) -> str:
            return os.path.join(index_dir, name)

        _write(path("terms.bin"),
               _compress("terms.bin", "\n".join(self._terms).encode("utf-8")))
        _write(path("termstats.bin"),
               _compress("termstats.bin",
                         _array_bytes(self._df) + _array_bytes(self._widths)))
        _write(path("postings.bin"),
               _compress("postings.bin", self._postings))
        _write(path("docids.bin"),
               _compress("docids.bin", "\n".join(self.doc_ids).encode("utf-8")))
        _write(path("doclen.bin"),
               _compress("doclen.bin", _array_bytes(self._doc_len)))

        with open(path("meta.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "format_version": FORMAT_VERSION,
                    "tokenizer_version": TOKENIZER_VERSION,
                    "num_docs": self.N,
                    "num_terms": len(self._terms),
                    "total_tokens": self.total_tokens,
                    "doc_len_width": self._doc_len.itemsize,
                },
                f,
            )

    @classmethod
    def load(cls, index_dir: str) -> "InvertedIndex":
        """Reconstruct an InvertedIndex purely from what save() wrote to
        `index_dir`. Called in a fresh process — do not rely on any state
        other than what's actually on disk in `index_dir`.

        """

        def path(name: str) -> str:
            return os.path.join(index_dir, name)

        with open(path("meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("format_version") != FORMAT_VERSION:
            raise ValueError(
                f"index format v{meta.get('format_version')} but this code reads "
                f"v{FORMAT_VERSION}; rebuild the index."
            )
        if meta.get("tokenizer_version") != TOKENIZER_VERSION:
            raise ValueError(
                f"index was built with tokeniser v{meta.get('tokenizer_version')} "
                f"but this code tokenises as v{TOKENIZER_VERSION}; rebuild the "
                f"index or queries will not match the postings."
            )

        idx = cls()
        n_terms = meta["num_terms"]
        idx.N = meta["num_docs"]
        idx.total_tokens = meta["total_tokens"]
        idx.avg_doc_len = idx.total_tokens / idx.N if idx.N else 0.0

        terms_blob = _decompress("terms.bin", _read(path("terms.bin"))).decode("utf-8")
        idx._terms = terms_blob.split("\n") if n_terms else []
        idx._term_id = dict(zip(idx._terms, range(n_terms)))

        stats = _decompress("termstats.bin", _read(path("termstats.bin")))
        cut = n_terms * 4
        idx._df = _unpack(stats[:cut], 4)
        idx._widths = _unpack(stats[cut:cut + n_terms], 1)

        idx._postings = memoryview(
            _decompress("postings.bin", _read(path("postings.bin"))))

        docids_blob = _decompress("docids.bin", _read(path("docids.bin"))).decode("utf-8")
        idx.doc_ids = docids_blob.split("\n") if idx.N else []

        idx._doc_len = _unpack(
            _decompress("doclen.bin", _read(path("doclen.bin"))),
            meta["doc_len_width"]
        )
        idx._rebuild_offsets()

        # Cheap guard against a truncated or half-written index directory.
        if len(idx._terms) != n_terms or len(idx.doc_ids) != idx.N:
            raise ValueError(
                f"index in {index_dir!r} is inconsistent with its meta.json "
                f"(terms {len(idx._terms)}/{n_terms}, docs {len(idx.doc_ids)}/{idx.N})."
            )
        return idx
