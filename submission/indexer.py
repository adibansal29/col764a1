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
import struct
import sys
import zlib
from array import array
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import accumulate, chain
from operator import sub as _sub
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from submission.corpus_utils import iter_corpus
from submission.porter import stem as porter_stem

_TOKEN_RE = re.compile(r"[a-z0-9]+")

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

FORMAT_VERSION = 3

TOKENIZER_VERSION = 3

_ZLIB_TEXT = 9
_BZ2_LEVEL = 9

_CODECS = {"postings.bin": "bz2", "docids.bin": "bz2", "doclen.bin": "bz2", "termstats.bin": "bz2", "terms.bin": "zlib"}

# postings.bin is ~35MB raw and takes far longer to compress than everything
# else combined, so it goes out as several independent bz2 streams instead of
# one. bz2 drops the GIL while it works, so a thread per block actually runs
# in parallel; the blocks cost about 9KB in ratio and save several seconds of
# build time, which is the metric that gets scored. Block count is fixed
# rather than derived from cpu_count() so the bytes on disk stay identical
# whatever machine builds them.
_BZ2_BLOCKS = 8
_BLOCK_MAGIC = b"BZB1"
_BLOCKED = {"postings.bin"}


def _compress_blocks(payload) -> bytes:
    view = memoryview(payload)
    total = len(view)
    blocks = [view[total * i // _BZ2_BLOCKS:total * (i + 1) // _BZ2_BLOCKS]
              for i in range(_BZ2_BLOCKS)]
    with ThreadPoolExecutor(max_workers=_BZ2_BLOCKS) as pool:
        packed = list(pool.map(lambda b: bz2.compress(b, _BZ2_LEVEL), blocks))
    header = struct.pack(f"<4sI{len(packed)}I", _BLOCK_MAGIC, len(packed),
                         *(len(p) for p in packed))
    return header + b"".join(packed)


def _decompress_blocks(payload: bytes) -> bytes:
    count = struct.unpack_from("<I", payload, 4)[0]
    sizes = struct.unpack_from(f"<{count}I", payload, 8)
    view = memoryview(payload)
    offset = 8 + 4 * count
    blocks = []
    for size in sizes:
        blocks.append(view[offset:offset + size])
        offset += size
    with ThreadPoolExecutor(max_workers=count) as pool:
        return b"".join(pool.map(bz2.decompress, blocks))


def _compress(name: str, payload) -> bytes:
    if name in _BLOCKED:
        return _compress_blocks(payload)
    if _CODECS[name] == "bz2":
        return bz2.compress(payload, _BZ2_LEVEL)
    return zlib.compress(payload, _ZLIB_TEXT)


def _decompress(name: str, payload: bytes) -> bytes:
    if name in _BLOCKED and payload[:4] == _BLOCK_MAGIC:
        return _decompress_blocks(payload)
    if _CODECS[name] == "bz2":
        return bz2.decompress(payload)
    return zlib.decompress(payload)

_STEM_CACHE: Dict[str, str] = {}


def tokenize(text: str) -> List[str]:
    """Lowercase, alphanumeric-only tokenization."""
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


# Parallel tokenising is only worth the process startup on a corpus big enough
# to amortise it, and only where there are cores to use.
_PARALLEL_MIN_BYTES = 20_000_000
_PARALLEL_MAX_WORKERS = 8


def _worker_count(path: str) -> int:
    try:
        if os.path.getsize(path) < _PARALLEL_MIN_BYTES:
            return 1
        cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    except OSError:
        return 1
    return max(1, min(_PARALLEL_MAX_WORKERS, cores))


def _shard_postings(job):
    """Tokenise one byte range of a corpus.jsonl, in a worker process.

    Returns flat buffers rather than dicts or Counters: the parent has to
    unpickle whatever comes back, and object graphs cost far more to ship than
    the same data as raw bytes. Doc ids are numbered from zero within the
    shard; the parent shifts them into place.
    """
    path, start, end = job
    local: Dict[str, int] = {}
    plist: List[List[int]] = []
    doc_ids: List[str] = []
    doc_lens = array("i")
    total = 0

    with open(path, "rb") as f:
        f.seek(start)
        if start:
            f.readline()          # the split landed mid-line; that line is the previous shard's
        while f.tell() < end:
            raw = f.readline()
            if not raw:
                break
            line = raw.decode("utf-8").strip()
            if not line:
                continue
            obj = json.loads(line)
            doc_ids.append(obj["doc_id"])
            tokens = tokenize(obj["text"])
            doc_lens.append(len(tokens))
            total += len(tokens)
            doc_int = len(doc_ids) - 1
            for term, tf in Counter(tokens).items():
                tid = local.get(term)
                if tid is None:
                    tid = local[term] = len(plist)
                    plist.append([])
                p = plist[tid]
                p.append(doc_int)
                p.append(tf)

    terms: List[Optional[str]] = [None] * len(local)
    for term, tid in local.items():
        terms[tid] = term
    lens = array("i", (len(p) >> 1 for p in plist))
    flat = array("i", chain.from_iterable(plist))
    return doc_ids, doc_lens.tobytes(), terms, lens.tobytes(), flat.tobytes(), total


def _merge_shards(parts):
    """Stitch shard results into exactly what _encode() expects.

    Each shard already has its postings grouped by term and ascending by doc,
    and the shards cover increasing doc ranges. So concatenating a term's runs
    in shard order is already correct global order -- no sort over the 12M
    postings is needed, only a cumsum over the ~1M runs.
    """
    import numpy as np

    doc_ids: List[str] = []
    doc_len_parts = []
    total = 0
    for part in parts:
        doc_ids.extend(part[0])
        doc_len_parts.append(np.frombuffer(part[1], dtype=np.int32))
        total += part[5]
    doc_lens = np.concatenate(doc_len_parts).tolist() if doc_len_parts else []

    # sorted() so the global term ids match the order _encode() would pick
    vocab = sorted({term for part in parts for term in part[2]})
    gid_of = {term: i for i, term in enumerate(vocab)}

    run_gid, run_len, run_src, run_shard, flats = [], [], [], [], []
    base = 0
    for index, part in enumerate(parts):
        terms = part[2]
        lens = np.frombuffer(part[3], dtype=np.int32).astype(np.int64)
        flat = np.frombuffer(part[4], dtype=np.int32).copy()
        if base:
            flat[0::2] += base            # shard-local doc ids -> global
        base += len(part[0])
        flats.append(flat)
        run_gid.append(np.fromiter((gid_of[t] for t in terms), dtype=np.int64, count=len(terms)))
        run_len.append(lens)
        starts = np.zeros(len(lens) + 1, dtype=np.int64)
        np.cumsum(lens * 2, out=starts[1:])
        run_src.append(starts[:-1])
        run_shard.append(np.full(len(terms), index, dtype=np.int32))

    shard_base = np.cumsum([0] + [len(f) for f in flats[:-1]], dtype=np.int64)
    run_src = np.concatenate([s + b for s, b in zip(run_src, shard_base)])
    run_gid = np.concatenate(run_gid)
    run_len = np.concatenate(run_len)
    run_shard = np.concatenate(run_shard)
    big = np.concatenate(flats)

    order = np.lexsort((run_shard, run_gid))
    sorted_len = run_len[order] * 2
    dest = np.zeros(len(sorted_len) + 1, dtype=np.int64)
    np.cumsum(sorted_len, out=dest[1:])
    gather = (np.repeat(run_src[order], sorted_len)
              + np.arange(int(dest[-1]), dtype=np.int64)
              - np.repeat(dest[:-1], sorted_len))
    packed = big[gather].tolist()

    bounds = np.zeros(len(vocab) + 1, dtype=np.int64)
    np.add.at(bounds, run_gid + 1, run_len * 2)
    np.cumsum(bounds, out=bounds)
    postings = {term: packed[bounds[i]:bounds[i + 1]] for i, term in enumerate(vocab)}
    return postings, doc_ids, doc_lens, total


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

    def build(self, corpus: Iterable[Tuple[str, str]]) -> None:
        self._finish(*self._count(corpus))

    def build_from_path(self, corpus_path: str) -> None:
        """Same index as build(iter_corpus(path)), but tokenises the corpus in
        parallel when that is worth doing.

        Tokenising is ~75% of build time and is the metric the leaderboard
        scores, so it is worth splitting across cores. It falls back to the
        serial path on small corpora, on machines with too few cores to gain
        anything, and on any failure to start workers -- the index produced by
        either route is byte-for-byte the same, so the fallback is free.
        """
        workers = _worker_count(corpus_path)
        if workers > 1:
            try:
                counted = self._parallel_count(corpus_path, workers)
            except Exception as exc:                       # pragma: no cover
                print(f"indexer: parallel build unavailable ({exc}); "
                      f"falling back to serial", file=sys.stderr)
            else:
                # _count() drops repeated doc_ids; shards cannot see each
                # other, so verify here and redo serially if that ever fires.
                if len(set(counted[1])) == len(counted[1]):
                    self._finish(*counted)
                    return
        self.build(iter_corpus(corpus_path))

    @classmethod
    def _parallel_count(cls, path: str, workers: int):
        size = os.path.getsize(path)
        jobs = [(path, size * i // workers, size * (i + 1) // workers)
                for i in range(workers)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(_shard_postings, jobs))
        return _merge_shards(parts)

    def _finish(self, postings, doc_ids, doc_lens, total_tokens) -> None:
        terms, df_values, width_values, buffer = self._encode(postings)

        self.doc_ids = doc_ids
        self.N = len(doc_ids)
        self.total_tokens = total_tokens
        self.avg_doc_len = total_tokens / self.N if self.N else 0.0
        self._terms = terms
        self._term_id = dict(zip(terms, range(len(terms))))
        self._df = array(_U32, df_values)
        self._widths = array(_U8, width_values)
        self._doc_len = array(_CODE_BY_WIDTH[_width_for(max(doc_lens, default=0))], doc_lens)
        self._postings = memoryview(buffer)
        self._rebuild_offsets()

    @staticmethod
    def _count(corpus):

        postings: Dict[str, List[int]] = {}
        doc_ids: List[str] = []
        doc_lens: List[int] = []
        seen = set()
        duplicates = 0
        total_tokens = 0
        get = postings.get

        for doc_id, text in corpus:
            if doc_id in seen:
                duplicates += 1
                continue
            if "\n" in doc_id:
                raise ValueError(f"doc_id {doc_id!r} contains a newline, which the on-disk doc_id table uses as its separator.")
            seen.add(doc_id)
            doc_int = len(doc_ids)
            doc_ids.append(doc_id)

            tokens = tokenize(text)
            doc_lens.append(len(tokens))
            total_tokens += len(tokens)

            for term, tf in Counter(tokens).items():
                p = get(term)
                if p is None:
                    postings[term] = [doc_int, tf]
                else:
                    p.append(doc_int)
                    p.append(tf)

        if duplicates:
            print(f"indexer: skipped {duplicates} document(s) with a repeated doc_id", file=sys.stderr)
        return postings, doc_ids, doc_lens, total_tokens

    @staticmethod
    def _encode(postings):
        terms = sorted(postings)
        df_values: List[int] = []
        width_values: List[int] = []
        chunks: List[bytes] = []

        for term in terms:
            p = postings.pop(term)
            docs = p[0::2]
            tfs = p[1::2]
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

    def document_frequency(self, term: str) -> int:
        tid = self._term_id.get(term)
        return self._df[tid] if tid is not None else 0

    def postings_raw(self, term: str) -> Optional[Tuple[memoryview, int, memoryview, int]]:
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
        raw = self.postings_raw(term)
        if raw is None:
            return None
        gap_bytes, wd, tf_bytes, wt = raw
        return accumulate(_unpack(gap_bytes, wd)), _unpack(tf_bytes, wt)

    def doc_ints(self, term: str) -> List[int]:
        raw = self.postings_raw(term)
        if raw is None:
            return []
        gap_bytes, wd, _tf_bytes, _wt = raw
        return list(accumulate(_unpack(gap_bytes, wd)))

    @property
    def doc_lengths(self) -> Sequence[int]:
        return self._doc_len

    @property
    def document_frequencies(self) -> Sequence[int]:
        return self._df

    def term_int(self, term: str) -> int:
        tid = self._term_id.get(term)
        return -1 if tid is None else tid

    @property
    def num_terms(self) -> int:
        return len(self._terms)

    @property
    def vocabulary(self) -> Sequence[str]:
        return self._terms

    def __repr__(self) -> str:
        return (f"<InvertedIndex docs={self.N} terms={self.num_terms} postings={len(self._postings)}B avgdl={self.avg_doc_len:.1f}>")

    def save(self, index_dir: str) -> None:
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
        def path(name: str) -> str:
            return os.path.join(index_dir, name)

        with open(path("meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"index format v{meta.get('format_version')} but this code reads v{FORMAT_VERSION}; rebuild the index.")
        if meta.get("tokenizer_version") != TOKENIZER_VERSION:
            raise ValueError(f"index was built with tokeniser v{meta.get('tokenizer_version')} but this code tokenises as v{TOKENIZER_VERSION}; rebuild the index or queries will not match the postings.")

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
            raise ValueError(f"index in {index_dir!r} is inconsistent with its meta.json (terms {len(idx._terms)}/{n_terms}, docs {len(idx.doc_ids)}/{idx.N}).")
        return idx
