# compression-core

Quantisation, mixed precision, packed containers and validation for small neural
networks. MIT licence; numpy only (torch for the optional `qat` extra). Independent of
evolution-core.

| Package | What |
|---|---|
| `quantization` | `QTensor`; int8..int2, mid-rise, ternary (1.6 bits), binary; per-row/column or grouped fp16 scales; entropy bits |
| `mixed_precision` | Importance-tiered precision per row: each tier any scheme, `keep` or `zero` |
| `packing` | `ccf1` (current container: JSON header, SHA-256 of payload, 64-byte alignment, packed codes + fp16 scales, deterministic; the reader validates the whole structure before decoding and raises `FormatError`); `nqd1` (deployment tier: fixed-stride 64-byte-aligned row tables in i16/i8/i4/t2 that a kernel gathers row by row, bit-exact decode rule `clamp(rint(f32(code) * f32(fp16 scale)))`); legacy `nqc1` and `pcm1`; `container.load` reads all three, `container.convert` rewrites to CCF1 and refuses if contents would change; `leb128` |
| `validation` | `roundtrip_exact`, `divergence` (whole-distribution KL/TV/top-1 per stratum, named outcome groups), `stratified_error` |
| `calibration` | Reserved: extracted when a second lab needs sensitivity analysis |
| `qat` | Straight-through fake quantisers that export exactly to `QTensor` (needs torch) |

Status: 0.1.0 draft. Golden equivalence holds for the tested components, QAT included
(torch 2.16, CPU). The real Stockfish-net round trip is a chess-lab gate, not tested here.

```bash
pip install "compression-core @ git+https://github.com/GeneralKnowledge/compression-core@v0.1.0"
python3 -m pytest -q
```

## Migration guarantees (tested separately)

1. Legacy NQC1 containers load, and convert to CCF1 with identical contents.
2. Legacy PCM1 files load (the two real reference files are in `tests/data/`), and convert with identical tensors and metadata.
3. The CCF1 writer is deterministic, and its payload checksum is verified on read.

Legacy files are not required to re-encode to the same bytes, only to the same
contents. Legacy readers and writers stay until every experiment that used them has
moved.

Golden tests compare against verbatim copies of the original code in
`tests/reference/`. Where the code came from: [PROVENANCE.md](PROVENANCE.md).
