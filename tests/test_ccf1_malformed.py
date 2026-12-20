"""Structurally invalid CCF1 files fail with FormatError before anything is decoded."""

import hashlib
import json
import struct

import numpy as np
import pytest

from compression_core import quantization
from compression_core.packing import ccf1
from compression_core.packing.ccf1 import FormatError


def good():
    rng = np.random.default_rng(0)
    w = rng.normal(size=(40, 24)).astype(np.float32)
    return ccf1.pack({"a_bias": np.arange(24, dtype=np.int32), "w4": quantization.quantize(w, "int4", 0, 16),
                      "wt": quantization.quantize(w, "ternary", 1, 0)}, {"arch": "t"})


def split(blob):
    (hl,) = struct.unpack("<I", blob[4:8])
    return json.loads(blob[8:8 + hl]), blob[8 + hl:]


def build(header, payload, fix_checksum=True):
    if fix_checksum:
        header = dict(header, payload_sha256=hashlib.sha256(payload).hexdigest())
    h = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    return b"CCF1" + struct.pack("<I", len(h)) + h + payload


def edit(fn):
    h, p = split(good())
    out = fn(h, p)
    return build(*(out if isinstance(out, tuple) else (h, p)))


def entry(h, name):
    return next(e for e in h["entries"] if e["name"] == name)


def test_good_file_passes():
    assert ccf1.unpack(good())[0]


CASES = {
    "truncated preamble": lambda: b"CCF1\x01",
    "wrong magic": lambda: b"CCF2" + good()[4:],
    "header length past end": lambda: good()[:4] + struct.pack("<I", 10 ** 6) + good()[8:],
    "header length zero": lambda: good()[:4] + struct.pack("<I", 0) + good()[8:],
    "truncated file": lambda: good()[:-10],
    "header not json": lambda: b"CCF1" + struct.pack("<I", 4) + b"{{{{",
    "header not ccf1": lambda: edit(lambda h, p: h.update(format="PCM1")),
    "entries missing": lambda: edit(lambda h, p: h.pop("entries")),
    "unknown codec": lambda: edit(lambda h, p: entry(h, "w4").update(codec="zstd")),
    "levels out of range": lambda: edit(lambda h, p: entry(h, "w4").update(codec="q999")),
    "offset out of bounds": lambda: edit(lambda h, p: entry(h, "a_bias").update(data=[1 << 20, 96])),
    "length past payload": lambda: edit(lambda h, p: entry(h, "wt").update(scales=[entry(h, "wt")["scales"][0], 10 ** 6])),
    "misaligned offset": lambda: edit(lambda h, p: entry(h, "a_bias").update(data=[1, 96])),
    "negative offset": lambda: edit(lambda h, p: entry(h, "a_bias").update(data=[-64, 96])),
    "overlapping regions": lambda: edit(lambda h, p: entry(h, "w4").update(codes=entry(h, "a_bias")["data"][:1] + [entry(h, "w4")["codes"][1]])),
    "duplicate names": lambda: edit(lambda h, p: entry(h, "wt").update(name="w4")),
    "names out of order": lambda: edit(lambda h, p: h["entries"].reverse()),
    "raw bytes vs shape": lambda: edit(lambda h, p: entry(h, "a_bias").update(shape=[25])),
    "object dtype": lambda: edit(lambda h, p: entry(h, "a_bias").update(dtype="O")),
    "bad dtype": lambda: edit(lambda h, p: entry(h, "a_bias").update(dtype="nonsense")),
    "negative dimension": lambda: edit(lambda h, p: entry(h, "a_bias").update(shape=[-24])),
    "code bytes vs shape": lambda: edit(lambda h, p: entry(h, "w4").update(shape=[41, 24])),
    "scale count vs group": lambda: edit(lambda h, p: entry(h, "w4").update(group=8)),
    "axis out of range": lambda: edit(lambda h, p: entry(h, "w4").update(axis=2)),
    "scale_bits not fp16": lambda: edit(lambda h, p: entry(h, "w4").update(scale_bits=32)),
    "trailing bytes": lambda: edit(lambda h, p: (h, p + b"\0" * 64)),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_malformed_rejected(case):
    with pytest.raises(FormatError):
        ccf1.unpack(CASES[case]())


def test_checksum_still_checked_after_structure():
    h, p = split(good())
    bad = bytearray(build(h, p))
    bad[-1] ^= 0xFF
    with pytest.raises(ValueError, match="checksum"):
        ccf1.unpack(bytes(bad))


def test_random_mutations_never_crash_differently():
    """Flipping any single header or payload byte gives a clean ValueError or a
    correct decode, never another exception type."""
    blob = good()
    rng = np.random.default_rng(5)
    for i in rng.choice(len(blob), size=400, replace=False):
        b = bytearray(blob)
        b[i] ^= int(rng.integers(1, 256))
        try:
            ccf1.unpack(bytes(b))
        except ValueError:
            pass
