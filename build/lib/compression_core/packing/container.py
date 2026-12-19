"""Container migration contract.

Three separate guarantees, tested separately:
  1. Legacy NQC1 containers still load (reader "nqc1").
  2. Legacy PCM1 files still load (reader "pcm1").
  3. The new writer is deterministic: the same input gives the same bytes and the
     payload checksum in its header verifies.

Legacy files are NOT required to re-encode to identical new-format bytes. They are
required to decode to identical contents: same tensor names, dtypes, shapes and
values, and the same metadata. Legacy readers stay until every dependent experiment
has migrated.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Mapping, Protocol

import numpy as np


@dataclass
class Decoded:
    tensors: Mapping[str, np.ndarray]    # flattened contents (see `flatten`)
    meta: Mapping = field(default_factory=dict)
    fmt: str = ""                        # which reader produced it
    entries: Mapping = field(default_factory=dict)   # name -> QTensor | ndarray, as stored


class Reader(Protocol):
    name: str

    def sniff(self, blob: bytes) -> bool: ...
    def read(self, blob: bytes) -> Decoded: ...


class Writer(Protocol):
    name: str

    def write(self, tensors: Mapping, meta: Mapping) -> bytes: ...


@dataclass(frozen=True)
class Difference:
    where: str
    what: str


def differences(a: Decoded, b: Decoded, meta_keys: tuple | None = None) -> list[Difference]:
    """Content comparison: names, dtypes, shapes, exact values, then metadata
    (all keys, or only `meta_keys` when a format adds bookkeeping fields)."""
    out = []
    if set(a.tensors) != set(b.tensors):
        out.append(Difference("tensors", f"names differ: {sorted(set(a.tensors) ^ set(b.tensors))}"))
    for k in sorted(set(a.tensors) & set(b.tensors)):
        x, y = np.asarray(a.tensors[k]), np.asarray(b.tensors[k])
        if x.dtype != y.dtype:
            out.append(Difference(k, f"dtype {x.dtype} vs {y.dtype}"))
        elif x.shape != y.shape:
            out.append(Difference(k, f"shape {x.shape} vs {y.shape}"))
        elif x.tobytes() != y.tobytes():
            i = int(np.flatnonzero(x.reshape(-1).view(np.uint8) != y.reshape(-1).view(np.uint8))[0]) // x.itemsize
            out.append(Difference(k, f"first differing element {i}: {x.reshape(-1)[i]!r} vs {y.reshape(-1)[i]!r}"))
    keys = meta_keys if meta_keys is not None else tuple(sorted(set(a.meta) | set(b.meta)))
    for k in keys:
        if a.meta.get(k) != b.meta.get(k):
            out.append(Difference(f"meta.{k}", f"{a.meta.get(k)!r} vs {b.meta.get(k)!r}"))
    return out


def checksum(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def read_any(blob: bytes, readers: list) -> Decoded:
    hits = [r for r in readers if r.sniff(blob)]
    if len(hits) != 1:
        raise ValueError(f"{len(hits)} readers claim this blob: {[r.name for r in hits]}")
    return hits[0].read(blob)


def check_writer(writer: Writer, reader: Reader, tensors: Mapping, meta: Mapping) -> str:
    """Guarantee 3: two writes give identical bytes, and reading back gives the same
    contents. Returns the SHA-256 of the written bytes."""
    b1, b2 = writer.write(tensors, meta), writer.write(tensors, meta)
    if b1 != b2:
        raise AssertionError(f"{writer.name} is not deterministic")
    back = reader.read(b1)
    diffs = differences(decoded(tensors, meta, "input"), back, meta_keys=tuple(meta))
    if diffs:
        raise AssertionError(f"{writer.name} round trip differs: {diffs[:3]}")
    return checksum(b1)


# --- flattening and the readers ---------------------------------------------------------

QFIELDS = ("levels", "bits", "axis", "group", "midrise", "zero", "scale_bits")


def flatten(entries: Mapping) -> tuple[dict, dict]:
    """name -> QTensor | array  ->  (tensors, qmeta). A QTensor becomes '<name>#codes'
    (int8) and '<name>#scales' (float32 as stored), and its parameters go to
    qmeta['<name>#q'], so two containers compare by content whatever their layout."""
    from compression_core.quantization import QTensor
    t, q = {}, {}
    for k, v in entries.items():
        if isinstance(v, QTensor):
            t[k + "#codes"] = np.asarray(v.codes, np.int8)
            t[k + "#scales"] = np.asarray(v.scales, np.float32)
            q[k + "#q"] = {f: (float(getattr(v, f)) if f in ("bits", "zero") else
                               bool(v.midrise) if f == "midrise" else int(getattr(v, f))) for f in QFIELDS}
        else:
            t[k] = np.asarray(v)
    return t, q


def decoded(entries: Mapping, meta: Mapping, fmt: str) -> Decoded:
    t, q = flatten(entries)
    return Decoded(t, {**dict(meta), **q}, fmt, dict(entries))


class NQC1Reader:
    name = "nqc1"

    def sniff(self, blob):
        return blob[:4] == b"NQC1"

    def read(self, blob):
        from compression_core.packing import nqc1
        return decoded(nqc1.unpack(blob), {}, self.name)


class PCM1Reader:
    name = "pcm1"

    def sniff(self, blob):
        return blob[:4] == b"PCM1"

    def read(self, blob):
        from compression_core.packing import pcm1
        tensors, header = pcm1.unpack(blob)
        return decoded(tensors, header.get("meta", {}), self.name)


class CCF1Reader:
    name = "ccf1"

    def sniff(self, blob):
        return blob[:4] == b"CCF1"

    def read(self, blob):
        from compression_core.packing import ccf1
        entries, header = ccf1.unpack(blob)
        return decoded(entries, header.get("meta", {}), self.name)


class CCF1Writer:
    name = "ccf1"

    def write(self, entries, meta):
        from compression_core.packing import ccf1
        return ccf1.pack(dict(entries), dict(meta))


READERS = [NQC1Reader(), PCM1Reader(), CCF1Reader()]


def load(blob: bytes) -> Decoded:
    """Any supported container, legacy or current."""
    return read_any(blob, READERS)


def convert(blob: bytes, extra_meta: Mapping | None = None) -> bytes:
    """Legacy (or current) container -> CCF1, refusing if the contents change."""
    src = load(blob)
    meta = {k: v for k, v in src.meta.items() if not k.endswith("#q")}
    meta = {**meta, **(extra_meta or {})}
    out = CCF1Writer().write(src.entries, meta)
    diffs = differences(src, load(out), meta_keys=tuple(k for k in src.meta))
    if diffs:
        raise ValueError(f"conversion changed contents: {diffs[:3]}")
    return out
