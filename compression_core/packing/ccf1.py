"""CCF1: the unified container.

Layout: b"CCF1" | u32 header length | JSON header (sorted keys) | payload.
The header lists every entry in name order with its byte offset and length in the
payload (each part 64-byte aligned), the SHA-256 of the payload and free-form
metadata (architecture, source checkpoint, provenance). Two kinds of entry:

  codec "raw"      an array stored as is (little endian), like PCM1
  codec "q<L>"     a QTensor with L levels: bit-packed codes (same packing as NQC1)
                   plus fp16 scales, with bits, axis, group, midrise, zero, scale_bits

The writer is deterministic: the same entries and metadata give the same bytes.
"""

from __future__ import annotations

import hashlib
import json
import struct

import numpy as np

from compression_core.packing.nqc1 import pack_codes, unpack_codes
from compression_core.quantization import QTensor

MAGIC = b"CCF1"
ALIGN = 64


def _le(a: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a)
    return a.astype(a.dtype.newbyteorder("<"), copy=False)


def pack(entries: dict, meta: dict | None = None) -> bytes:
    chunks, off, index = [], 0, []

    def put(b: bytes) -> tuple[int, int]:
        nonlocal off
        pad = (-off) % ALIGN
        chunks.append(b"\0" * pad)
        off += pad
        start = off
        chunks.append(b)
        off += len(b)
        return start, len(b)

    for name in sorted(entries):
        e = entries[name]
        if isinstance(e, QTensor):
            co, cn = put(pack_codes(e.codes, e.levels, e.midrise))
            so, sn = put(_le(e.scales.astype(np.float16)).tobytes())
            index.append({"name": name, "codec": f"q{e.levels}", "shape": list(e.codes.shape), "bits": e.bits,
                          "axis": e.axis, "group": e.group, "midrise": bool(e.midrise), "zero": float(e.zero),
                          "scale_bits": e.scale_bits, "codes": [co, cn], "scales": [so, sn],
                          "scales_shape": list(e.scales.shape)})
        else:
            a = _le(np.asarray(e))
            o, n = put(a.tobytes())
            index.append({"name": name, "codec": "raw", "dtype": a.dtype.str.lstrip("<>|="),
                          "shape": list(a.shape), "data": [o, n]})
    payload = b"".join(chunks)
    header = {"format": "CCF1", "entries": index, "payload_sha256": hashlib.sha256(payload).hexdigest(),
              "meta": meta or {}}
    h = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    return MAGIC + struct.pack("<I", len(h)) + h + payload


def unpack(blob: bytes, verify: bool = True) -> tuple[dict, dict]:
    if blob[:4] != MAGIC:
        raise ValueError("not a CCF1 container")
    (hl,) = struct.unpack("<I", blob[4:8])
    header = json.loads(blob[8:8 + hl])
    payload = blob[8 + hl:]
    if verify and hashlib.sha256(payload).hexdigest() != header["payload_sha256"]:
        raise ValueError("CCF1 payload checksum mismatch")
    out = {}
    for e in header["entries"]:
        if e["codec"] == "raw":
            o, n = e["data"]
            dt = np.dtype(e["dtype"]).newbyteorder("<")
            out[e["name"]] = np.frombuffer(payload, dt, int(np.prod(e["shape"])) if e["shape"] else 1, o) \
                .reshape(e["shape"]).astype(dt.newbyteorder("="))
        else:
            levels = int(e["codec"][1:])
            co, cn = e["codes"]
            so, sn = e["scales"]
            count = int(np.prod(e["shape"]))
            codes = unpack_codes(payload[co:co + cn], levels, count, e["midrise"]).reshape(e["shape"])
            scales = np.frombuffer(payload[so:so + sn], np.dtype("<f2")).astype(np.float32).reshape(e["scales_shape"])
            out[e["name"]] = QTensor(codes, scales, bits=e["bits"], levels=levels, axis=e["axis"], group=e["group"],
                                     zero=e["zero"], scale_bits=e["scale_bits"], midrise=e["midrise"])
    return out, header
