"""Use the documented public interfaces the way an external lab would (run from
outside the checkout, against the installed package, without torch)."""

import os
import sys

import numpy as np

import compression_core
from compression_core import mixed_precision, quantization, validation
from compression_core.packing import ccf1, container, nqc1, pcm1

assert not os.path.exists(os.path.join(os.getcwd(), "compression_core")), "run from outside the checkout"
w = np.random.default_rng(0).normal(size=(64, 32)).astype(np.float32)
entries = {s: quantization.quantize(w, s, 0, 16) for s in ("int8", "int4", "ternary", "binary")}
entries["bias"] = np.arange(32, dtype=np.int32)
h = container.check_writer(container.CCF1Writer(), container.CCF1Reader(), entries, {"arch": "smoke"})
legacy = nqc1.pack(entries)
assert container.differences(container.load(legacy), container.load(container.convert(legacy))) == []
p = pcm1.pack({"W1": w}, {"arch": "smoke"})
assert container.load(container.convert(p)).meta["arch"] == "smoke"
tier = mixed_precision.assign_tiers(np.abs(w).sum(1), [(0.7, "int8"), (0.3, "ternary")])
mixed_precision.quantize_rows(w, tier, [(0.7, "int8"), (0.3, "ternary")], group=16)
validation.roundtrip_exact({"b": entries["bias"]}, ccf1.pack({"b": entries["bias"]}), lambda b: ccf1.unpack(b)[0])
try:
    ccf1.unpack(b"CCF1\x00")
    raise SystemExit("malformed file accepted")
except ccf1.FormatError:
    pass
assert "torch" not in sys.modules
print("compression-core", compression_core.__version__, "smoke ok", h[:12], file=sys.stderr)
