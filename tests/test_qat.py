"""QAT helpers (optional extra) against the original. Skipped where torch is absent."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from compression_core import qat as new_qat  # noqa: E402
from reference.nnuec_8846ec7 import qat as old_qat  # noqa: E402


@pytest.mark.parametrize("scheme", ["ternary", "int4", "int8"])
def test_qat_identical(scheme):
    w = torch.tensor(np.random.default_rng(0).normal(size=(128, 32)).astype(np.float32))
    assert torch.equal(old_qat.fake_quant(w, scheme, 16), new_qat.fake_quant(w, scheme, 16))
    a, b = old_qat.to_qtensor(w, scheme, 16), new_qat.to_qtensor(w, scheme, 16)
    assert np.array_equal(a.codes, b.codes) and np.array_equal(a.scales, b.scales)


@pytest.mark.parametrize("scheme", ["ternary", "int4", "int8"])
def test_qat_export_survives_ccf1(scheme):
    from compression_core.packing import ccf1
    w = torch.tensor(np.random.default_rng(1).normal(size=(64, 16)).astype(np.float32))
    q = new_qat.to_qtensor(w, scheme, 16)
    back = ccf1.unpack(ccf1.pack({"w": q}))[0]["w"]
    assert np.array_equal(back.codes, q.codes) and np.array_equal(back.scales, q.scales)
    assert np.array_equal(back.dequant(), q.dequant())
