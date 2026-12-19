"""Golden equivalence against verbatim copies of the originals (tests/reference/,
commit in the directory name): same inputs, same outputs, same bytes."""

import os

import numpy as np
import pytest

from compression_core import mixed_precision as new_mixed
from compression_core import quantization as new_quant
from compression_core import validation
from compression_core.packing import leb128 as new_leb, nqc1 as new_nqc1, pcm1 as new_pcm1
from reference.nnuec_8846ec7 import leb128 as old_leb, mixed as old_mixed, pack as old_pack, quant as old_quant
from reference.poker_2d98d11 import divergence as old_div, pcm as old_pcm

SCHEMES = ["int8", "int6", "int5", "int4", "int3", "int2", "mr2", "mr3", "ternary", "binary"]
DATA = os.path.join(os.path.dirname(__file__), "data")


def weights(seed=0, shape=(200, 64)):
    return (np.random.default_rng(seed).standard_t(3, size=shape) * 20).astype(np.float32)


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("axis,group", [(0, 0), (0, 64), (1, 32), (0, 48)])
def test_quantisers_and_nqc1_bytes_identical(scheme, axis, group):
    w = weights()
    a, b = old_quant.quantize(w, scheme, axis, group), new_quant.quantize(w, scheme, axis, group)
    assert np.array_equal(a.codes, b.codes) and np.array_equal(a.scales, b.scales)
    assert (a.bits, a.levels, a.midrise) == (b.bits, b.levels, b.midrise)
    assert old_pack.pack({"w": a}) == new_nqc1.pack({"w": b})
    assert old_quant.entropy_bits(a.codes) == new_quant.entropy_bits(b.codes)


def test_mixed_identical():
    rng = np.random.default_rng(1)
    w = rng.integers(-300, 300, size=(500, 64)).astype(np.int16)
    imp = rng.exponential(size=500) * (rng.random(500) > 0.3)
    tiers = [(0.6, "int8"), (0.3, "int4"), (0.09, "ternary"), (0.01, "zero")]
    ta, tb = old_mixed.assign_tiers(imp, tiers), new_mixed.assign_tiers(imp, tiers)
    assert np.array_equal(ta, tb)
    da, pa = old_mixed.quantize_rows(w, ta, tiers, group=32)
    db, pb = new_mixed.quantize_rows(w, tb, tiers, group=32)
    assert np.array_equal(da, db)
    ea = {"m.tier": ta.astype(np.uint8), **{f"m.t{t}": q for t, _, q, _ in pa if q is not None}}
    eb = {"m.tier": tb.astype(np.uint8), **{f"m.t{t}": q for t, _, q, _ in pb if q is not None}}
    assert old_pack.pack(ea) == new_nqc1.pack(eb)
    assert np.array_equal(old_pack.materialise(old_pack.unpack(old_pack.pack(ea)))["m"],
                          new_nqc1.materialise(new_nqc1.unpack(new_nqc1.pack(eb)))["m"])


def test_leb128_identical():
    v = np.random.default_rng(2).integers(-2 ** 31, 2 ** 31 - 1, size=20000).astype(np.int64)
    v[:50] = [0, -1, 1, 63, 64, -64, -65, 127, 128, -128] * 5
    assert old_leb.encode(v) == new_leb.encode(v)
    assert np.array_equal(old_leb.decode(new_leb.encode(v)), new_leb.decode(new_leb.encode(v)))


@pytest.mark.parametrize("name", ["bc.pcm", "ppo_cloud_it115.pcm"])
def test_pcm1_real_files_identical(name):
    blob = open(os.path.join(DATA, name), "rb").read()
    ta, ha = old_pcm.unpack(blob)
    tb, hb = new_pcm1.unpack(blob)
    assert ha == hb and sorted(ta) == sorted(tb)
    for k in ta:
        assert ta[k].dtype == tb[k].dtype and np.array_equal(ta[k], tb[k])
    assert old_pcm.pack(ta, ha["meta"]) == new_pcm1.pack(tb, hb["meta"]) == blob


def test_divergence_identical():
    rng = np.random.default_rng(3)
    n = 3000
    p = rng.dirichlet(np.ones(6), size=n)
    q = np.clip(p + rng.normal(0, 0.02, size=p.shape), 1e-4, None)
    q /= q.sum(1, keepdims=True)
    strata = {"pre": rng.random(n) < 0.4, "multi": rng.random(n) < 0.3, "empty": np.zeros(n, bool)}
    weak = rng.random(n) < 0.25
    old = old_div.compare(p, q, strata, weak)
    new = validation.divergence(p, q, strata, groups={"raise": old_div.RAISES, "allin": [old_div.ALL_IN]},
                                focus=weak, focus_name="bluff")
    assert old.keys() == new.keys()
    for k in old:
        assert old[k] == pytest.approx(new[k], abs=1e-15), k
