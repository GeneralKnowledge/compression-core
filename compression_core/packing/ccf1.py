"""CCF1: the unified container.

Layout: b"CCF1" | u32 header length | JSON header (sorted keys) | payload.
The header lists every entry in name order with its byte offset and length in the
payload (each part 64-byte aligned), the SHA-256 of the payload and free-form
metadata (architecture, source checkpoint, provenance). Two kinds of entry:

  codec "raw"      an array stored as is (little endian), like PCM1
  codec "q<L>"     a QTensor with L levels: bit-packed codes (same packing as NQC1)
                   plus fp16 scales, with bits, axis, group, midrise, zero, scale_bits

The writer is deterministic: the same entries and metadata give the same bytes.
The reader validates the whole structure before decoding anything (`validate`):
preamble and header length, header schema, codecs and their parameters, region
bounds and alignment, region overlap, duplicate or unsorted names, byte counts
against shapes, scale counts against axis/group, and no trailing bytes; then the
payload checksum. A checksum catches accidental corruption; the structural checks
are what make a hostile or broken file fail cleanly.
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


class FormatError(ValueError):
    """A structurally invalid CCF1 file (raised before any tensor is decoded)."""


RAW_KINDS = "biuf"          # bool, signed, unsigned, float; never object/void/strings
MAX_HEADER = 64 << 20


def packed_len(levels: int, count: int) -> int:
    """Bytes `pack_codes` produces for `count` codes with `levels` levels."""
    if levels == 3:
        return -(-count // 5)
    if levels == 2:
        return -(-count // 8)
    bits = int(np.ceil(np.log2(levels)))
    if bits == 8:
        return count
    if 8 % bits == 0:
        return -(-count // (8 // bits))
    return -(-count * bits // 8)


def _shape(x, what):
    if not isinstance(x, list) or not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in x):
        raise FormatError(f"{what}: shape must be a list of non-negative integers")
    return x


def _region(x, what, payload_len):
    if (not isinstance(x, list) or len(x) != 2 or
            not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in x)):
        raise FormatError(f"{what}: region must be [offset, length]")
    o, n = x
    if o % ALIGN:
        raise FormatError(f"{what}: offset {o} is not {ALIGN}-byte aligned")
    if o + n > payload_len:
        raise FormatError(f"{what}: region [{o}, {o + n}) runs past the payload ({payload_len} bytes)")
    return o, n


def validate(blob: bytes) -> tuple[dict, bytes]:
    """Check the whole structure; return (header, payload). Raises FormatError."""
    if len(blob) < 8:
        raise FormatError("truncated: shorter than the 8-byte preamble")
    if blob[:4] != MAGIC:
        raise FormatError("not a CCF1 container")
    (hl,) = struct.unpack("<I", blob[4:8])
    if hl == 0 or hl > MAX_HEADER or 8 + hl > len(blob):
        raise FormatError(f"invalid header length {hl} for a {len(blob)}-byte file")
    try:
        header = json.loads(blob[8:8 + hl])
    except (UnicodeDecodeError, ValueError) as e:
        raise FormatError(f"header is not valid JSON: {e}") from None
    if not isinstance(header, dict) or header.get("format") != "CCF1":
        raise FormatError("header is not a CCF1 header")
    entries, meta, digest = header.get("entries"), header.get("meta"), header.get("payload_sha256")
    if not isinstance(entries, list) or not isinstance(meta, dict) or not isinstance(digest, str):
        raise FormatError("header needs entries (list), meta (object) and payload_sha256 (string)")
    payload = blob[8 + hl:]
    names, regions = [], []
    for i, e in enumerate(entries):
        if not isinstance(e, dict) or not isinstance(e.get("name"), str) or not e["name"]:
            raise FormatError(f"entry {i}: needs a non-empty name")
        name, codec = e["name"], e.get("codec")
        names.append(name)
        shape = _shape(e.get("shape"), name)
        count = int(np.prod(shape)) if shape else 1
        if codec == "raw":
            try:
                dt = np.dtype(e.get("dtype"))
            except TypeError:
                raise FormatError(f"{name}: unknown dtype {e.get('dtype')!r}") from None
            if dt.kind not in RAW_KINDS or dt.hasobject:
                raise FormatError(f"{name}: dtype {dt} is not allowed")
            o, n = _region(e.get("data"), name, len(payload))
            if n != count * dt.itemsize:
                raise FormatError(f"{name}: {n} bytes stored, shape {shape} x {dt} needs {count * dt.itemsize}")
            regions.append((o, n, name))
        elif isinstance(codec, str) and codec[:1] == "q" and codec[1:].isdigit():
            levels = int(codec[1:])
            if not 2 <= levels <= 256:
                raise FormatError(f"{name}: {levels} levels is outside 2..256")
            axis, group = e.get("axis"), e.get("group")
            if not shape or not isinstance(axis, int) or not 0 <= axis < len(shape):
                raise FormatError(f"{name}: axis {axis!r} invalid for shape {shape}")
            if not isinstance(group, int) or group < 0:
                raise FormatError(f"{name}: group must be a non-negative integer")
            if not isinstance(e.get("midrise"), bool) or e.get("scale_bits") != 16:
                raise FormatError(f"{name}: midrise must be boolean and scale_bits 16 (fp16)")
            if not isinstance(e.get("bits"), (int, float)) or not 0 < e["bits"] <= 8:
                raise FormatError(f"{name}: bits must be in (0, 8]")
            n_axis = shape[axis]
            g = n_axis if group == 0 else group
            groups = (count // n_axis) * (-(-n_axis // g)) if n_axis and g else 0
            sshape = _shape(e.get("scales_shape"), name + " scales")
            if (int(np.prod(sshape)) if sshape else 1) != groups:
                raise FormatError(f"{name}: {int(np.prod(sshape))} scales, shape/axis/group need {groups}")
            co, cn = _region(e.get("codes"), name + " codes", len(payload))
            so, sn = _region(e.get("scales"), name + " scales", len(payload))
            if cn != packed_len(levels, count):
                raise FormatError(f"{name}: {cn} code bytes, {count} codes at {levels} levels need {packed_len(levels, count)}")
            if sn != groups * 2:
                raise FormatError(f"{name}: {sn} scale bytes, {groups} fp16 scales need {groups * 2}")
            regions += [(co, cn, name + " codes"), (so, sn, name + " scales")]
        else:
            raise FormatError(f"{name}: unknown codec {codec!r}")
    if len(set(names)) != len(names):
        raise FormatError(f"duplicate entry names: {sorted({n for n in names if names.count(n) > 1})}")
    if names != sorted(names):
        raise FormatError("entries are not in name order")
    regions.sort()
    for (o1, n1, a), (o2, _, b) in zip(regions, regions[1:]):
        if o1 + n1 > o2:
            raise FormatError(f"regions overlap: {a} and {b}")
    end = max((o + n for o, n, _ in regions), default=0)
    if len(payload) != end:
        raise FormatError(f"payload is {len(payload)} bytes, entries end at {end}")
    return header, payload


def unpack(blob: bytes, verify: bool = True) -> tuple[dict, dict]:
    """Validate structure, then (by default) the payload checksum, then decode."""
    header, payload = validate(blob)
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
