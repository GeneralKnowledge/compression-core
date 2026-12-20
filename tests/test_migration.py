"""The three container guarantees: legacy NQC1 loads, legacy PCM1 loads, CCF1 writer
deterministic with a verified checksum. Legacy files must decode to identical
contents; they are not required to re-encode to identical bytes."""

import os

import numpy as np
import pytest

from compression_core import mixed_precision, quantization
from compression_core.packing import ccf1, container, nqc1, pcm1

DATA = os.path.join(os.path.dirname(__file__), "data")


def entries():
    rng = np.random.default_rng(0)
    w = (rng.standard_t(3, size=(96, 40)) * 20).astype(np.float32)
    e = {f"w_{s}": quantization.quantize(w, s, 0, 32) for s in ("int8", "int4", "mr2", "ternary", "binary")}
    e["bias"] = rng.integers(-1000, 1000, size=40).astype(np.int32)
    e["psqt"] = rng.integers(-5, 5, size=(7, 3)).astype(np.int16)
    return e


def test_legacy_nqc1_loads_and_converts():
    blob = nqc1.pack(entries())
    src = container.load(blob)
    assert src.fmt == "nqc1"
    out = container.convert(blob, {"converted_from": "nqc1"})
    assert out != blob
    dst = container.load(out)
    assert dst.fmt == "ccf1"
    assert container.differences(src, dst, meta_keys=tuple(src.meta)) == []
    # what inference sees is identical too
    a, b = nqc1.materialise(nqc1.unpack(blob)), nqc1.materialise(ccf1.unpack(out)[0])
    assert all(np.array_equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("name", ["bc.pcm", "ppo_cloud_it115.pcm"])
def test_legacy_pcm1_loads_and_converts(name):
    blob = open(os.path.join(DATA, name), "rb").read()
    src = container.load(blob)
    assert src.fmt == "pcm1" and src.meta
    out = container.convert(blob)
    dst = container.load(out)
    assert container.differences(src, dst, meta_keys=tuple(src.meta)) == []


def test_ccf1_deterministic_and_checksummed():
    e = entries()
    h = container.check_writer(container.CCF1Writer(), container.CCF1Reader(), e, {"arch": "test"})
    assert h == container.check_writer(container.CCF1Writer(), container.CCF1Reader(), dict(reversed(list(e.items()))),
                                       {"arch": "test"})
    blob = bytearray(ccf1.pack(e, {"arch": "test"}))
    blob[-1] ^= 1
    with pytest.raises(ValueError, match="checksum"):
        ccf1.unpack(bytes(blob))


def test_tiered_roundtrip_ccf1():
    rng = np.random.default_rng(1)
    w = rng.integers(-300, 300, size=(500, 64)).astype(np.int16)
    imp = rng.exponential(size=500) * (rng.random(500) > 0.3)
    tiers = [(0.6, "int8"), (0.3, "int4"), (0.09, "ternary"), (0.01, "zero")]
    tier = mixed_precision.assign_tiers(imp, tiers)
    deq, parts = mixed_precision.quantize_rows(w, tier, tiers, group=32)
    e = {"m.tier": tier.astype(np.uint8), **{f"m.t{t}": q for t, _, q, _ in parts if q is not None}}
    got = nqc1.materialise(ccf1.unpack(ccf1.pack(e))[0])["m"]
    assert np.array_equal(got, deq)


def test_ambiguous_or_unknown_blob_refused():
    with pytest.raises(ValueError):
        container.load(b"XXXX0000")


def test_pcm1_writer_still_reproduces_old_files():
    blob = open(os.path.join(DATA, "bc.pcm"), "rb").read()
    t, h = pcm1.unpack(blob)
    assert pcm1.pack(t, h["meta"]) == blob
