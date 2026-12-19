"""compression-core: quantisation, mixed precision, packing and validation.

  quantization     QTensor; int8..int2, mid-rise, ternary, binary; grouped scales
  mixed_precision  importance-tiered precision per row (keep / zero / any scheme)
  packing          CCF1 container (current), NQC1 and PCM1 (legacy readers), LEB128
  validation       exact round trips, stratified divergence and error
  calibration      reserved (see its docstring)
  qat              optional, needs torch: straight-through fake quantisers

Independent of evolution-core; numpy only (torch for qat)."""

__version__ = "0.1.0"
