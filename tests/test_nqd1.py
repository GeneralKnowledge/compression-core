"""NQD1 deployment tier: golden equivalence with the chess lab original (1060 00d26bf)
and the properties a kernel relies on."""

import numpy as np
import pytest

from compression_core import quantization as quant
from compression_core.packing import nqd1
from reference.nnuec_00d26bf import deploy as old_deploy, quant as old_quant


def _ft(seed=0, rows=700, cols=128):
    return (np.random.default_rng(seed).standard_t(3, size=(rows, cols)) * 40).astype(np.float32)


def _segments(qmod, w):
    """Three segments: int16 exact, int4 per-row groups of 64, ternary per-column groups of 64."""
    rows = np.random.default_rng(1).permutation(w.shape[0])
    a, b, c = rows[:100], rows[100:400], rows[400:]
    return [(a, np.rint(w[a]).astype(np.int16)),
            (b, qmod.quantize(w[b], "int4", 1, 64)),
            (c, qmod.quantize(w[c], "ternary", 0, 64))], w.shape[0]


@pytest.mark.parametrize("fmt", ["i16", "i8", "i4", "t2"])
@pytest.mark.parametrize("cols", [128, 127, 33])
def test_row_encoding_identical_and_round_trips(fmt, cols):
    lo, hi = {"i16": (-32768, 32767), "i8": (-127, 127), "i4": (-7, 7), "t2": (-1, 1)}[fmt]
    codes = np.random.default_rng(cols).integers(lo, hi + 1, size=(50, cols))
    a, b = old_deploy.encode_rows(codes, fmt), nqd1.encode_rows(codes, fmt)
    assert np.array_equal(a, b) and a.shape[1] % 16 == 0
    assert np.array_equal(nqd1.decode_rows(b, fmt, cols), codes)


def test_file_bytes_and_decode_identical_to_original():
    w = _ft()
    old_tab = old_deploy.build_table(*_segments(old_quant, w))
    new_tab = nqd1.build_table(*_segments(quant, w))
    raw = {"bias": np.arange(128, dtype=np.int16)}
    a = old_deploy.write({"ft": old_tab}, raw, {"name": "t"})
    b = nqd1.write({"ft": new_tab}, raw, {"name": "t"})
    assert a == b
    assert np.array_equal(old_deploy.dequant_table(old_tab), nqd1.dequant_table(new_tab))
    assert old_deploy.row_bytes(old_tab) == nqd1.row_bytes(new_tab)


def test_read_back_decodes_to_the_same_matrix_and_sections_are_aligned():
    tab = nqd1.build_table(*_segments(quant, _ft(2)))
    blob = nqd1.write({"ft": tab}, {"bias": np.ones(4, np.int32)}, {"name": "t"})
    man, tables, raw = nqd1.read(blob)
    assert man["format"] == "NQD1" and all((man["body_off"] + s["off"]) % nqd1.ALIGN == 0 for s in man["sections"])
    assert np.array_equal(nqd1.dequant_table(tables["ft"]), nqd1.dequant_table(tab))
    assert np.array_equal(raw["bias"], np.ones(4, np.int32))
    with pytest.raises(ValueError):
        nqd1.read(b"XXXX" + blob[4:])


def test_decode_rule_matches_qtensor_dequant():
    """The documented rule: clamp(rint(f32(code) * f32(fp16 scale))) equals QTensor.dequant() + rint."""
    w = _ft(3, 256, 128)
    qt = quant.quantize(w, "int4", 1, 64)
    tab = nqd1.build_table([(np.arange(256), qt)], 256)
    ref = np.clip(np.rint(qt.dequant()), -32768, 32767).astype(np.int16)
    assert np.array_equal(nqd1.dequant_table(tab), ref)
