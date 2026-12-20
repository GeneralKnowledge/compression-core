"""compression-core stays domain-neutral, GPL-free and independent of evolution-core."""

import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "compression_core")
BANNED = re.compile(r"\b(chess|stockfish|nnue|nnuec|poker|pokerkit|bluff|mario|neat|elo|evolution_core)\b", re.I)


def files():
    for root, _, fs in os.walk(PKG):
        for f in fs:
            if f.endswith(".py"):
                yield os.path.join(root, f)


def test_no_domain_words():
    hits = [f"{os.path.relpath(p, ROOT)}:{i}: {l.strip()}" for p in files()
            for i, l in enumerate(open(p), 1) if BANNED.search(l)]
    assert not hits, "\n".join(hits)


def test_only_numpy_and_optional_torch():
    std = set(sys.stdlib_module_names) | {"compression_core", "__future__", "numpy"}
    bad = []
    for p in files():
        for i, l in enumerate(open(p), 1):
            m = re.match(r"\s*(?:from|import)\s+([A-Za-z_]\w*)", l)
            if m and m.group(1) not in std and not (m.group(1) == "torch" and os.sep + "qat" + os.sep in p):
                bad.append(f"{os.path.relpath(p, ROOT)}:{i}: {l.strip()}")
    assert not bad, bad


def test_import_loads_no_torch():
    code = ("import sys, compression_core, compression_core.quantization, compression_core.mixed_precision, "
            "compression_core.packing.container, compression_core.validation; "
            "bad=[m for m in sys.modules if m.startswith(('torch','chess','evolution_core'))]; assert not bad, bad")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
