# Provenance

Extracted from GeneralKnowledge/1060 (core extraction RFC, Stage 4). Copies, not moves:
the originals stay in their labs until each lab switches over in its own PR.

| Here | Source | Branch | Commit | PR | Changes |
|---|---|---|---|---|---|
| `quantization` | `experiments/chesslab/nnuec/quant.py` | claude/project-thread-r7kwmj | 8846ec7 | 1060#60 | docstring |
| `mixed_precision` | `nnuec/mixed.py` | r7kwmj | 8846ec7 | 1060#60 | import path, docstring |
| `packing/nqc1.py` | `nnuec/pack.py` | r7kwmj | 8846ec7 | 1060#60 | import path, docstring (now the legacy format) |
| `packing/nqd1.py` | `nnuec/deploy.py` | r7kwmj | 00d26bf | 1060#60 | import path, docstring wording (domain-neutral); golden test `tests/test_nqd1.py` |
| `packing/leb128.py` | `nnuec/leb128.py` | r7kwmj | 8846ec7 | 1060#60 | comments |
| `qat` | `nnuec/qat.py` | r7kwmj | 8846ec7 | 1060#60 | import path, comments |
| `packing/pcm1.py` | `poker-evolution-lab/compression/pcm.py` | claude/project-thread-jiim6c | 2d98d11 | 1060#59 | docstring (now a legacy format) |
| `validation.divergence` | `poker-evolution-lab/compression/divergence.py` | jiim6c | 2d98d11 | 1060#59 | action columns are parameters (`groups`, `focus`) instead of fixed indices; golden test gives identical numbers |
| `packing/container.py` | `experiments/cores-rfc/compression_core/container.py` | claude/project-thread-9gebyy | 851651f | 1060#61 | readers, flatten, convert added |
| `packing/ccf1.py` | new | | | | PCM1-style header with NQC1 packing |
| `tests/data/*.pcm` | `poker-evolution-lab/compression/reference/` | jiim6c | 2d98d11 | 1060#59 | none (our own trained weights) |

Not here, on purpose: `nnuec/sf18.py`, `nnuec/wasm.py`, `e1b/*` and the Stockfish
patch stay in the GPL-3.0-or-later chess lab. No Stockfish, python-chess or other GPL
code or data is included.
