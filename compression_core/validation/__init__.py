"""Checks that compression kept what matters: exact round trips and stratified divergence."""

from __future__ import annotations

from typing import Callable, Mapping

import numpy as np


def first_difference(a: np.ndarray, b: np.ndarray) -> int | None:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return -1
    d = np.flatnonzero(a.reshape(-1) != b.reshape(-1))
    return int(d[0]) if d.size else None


def roundtrip_exact(before: Mapping[str, np.ndarray], blob: bytes,
                    to_arrays: Callable[[bytes], Mapping[str, np.ndarray]]) -> None:
    """`to_arrays(blob)` must give back exactly `before` (same names, dtypes, shapes,
    values). Raises AssertionError naming the first differing tensor and index."""
    after = to_arrays(blob)
    if set(after) != set(before):
        raise AssertionError(f"names differ: {sorted(set(after) ^ set(before))}")
    for k in sorted(before):
        i = first_difference(before[k], after[k])
        if i is not None:
            raise AssertionError(f"{k}: differs at element {i}" if i >= 0 else f"{k}: dtype or shape differs")


def _kl(p, q, eps=1e-6):
    p = np.clip(p, eps, 1)
    q = np.clip(q, eps, 1)
    return (p * (np.log(p) - np.log(q))).sum(1)


def divergence(p_ref: np.ndarray, p_new: np.ndarray, strata: Mapping[str, np.ndarray] | None = None,
               groups: Mapping[str, list[int]] | None = None, focus: np.ndarray | None = None,
               focus_name: str = "focus") -> dict:
    """Whole-distribution comparison of two (N, K) probability arrays on the same
    inputs, overall ("all") and per stratum (name -> bool mask). `groups` names sets
    of outcome columns whose total frequency must survive (reported as
    '<group>_freq_ref' / '_new'); `focus` is an optional mask on which the first
    group's frequency is reported again as '<focus_name>_freq_ref' / '_new'."""
    groups = dict(groups or {})

    def block(sel):
        a, b = p_ref[sel], p_new[sel]
        out = {"n": int(sel.sum()), "kl_mean": float(_kl(a, b).mean()),
               "tv_mean": float(0.5 * np.abs(a - b).sum(1).mean()),
               "top_action_agree": float((a.argmax(1) == b.argmax(1)).mean())}
        for g, cols in groups.items():
            out[f"{g}_freq_ref"] = float(a[:, cols].sum(1).mean())
            out[f"{g}_freq_new"] = float(b[:, cols].sum(1).mean())
        if focus is not None and groups and (sel & focus).any():
            cols = next(iter(groups.values()))
            w = sel & focus
            out[f"{focus_name}_freq_ref"] = float(p_ref[w][:, cols].sum(1).mean())
            out[f"{focus_name}_freq_new"] = float(p_new[w][:, cols].sum(1).mean())
        return out

    n = len(p_ref)
    res = {"all": block(np.ones(n, bool))}
    for k, m in (strata or {}).items():
        if m.any():
            res[k] = block(m)
    return res


def stratified_error(ref: np.ndarray, new: np.ndarray, strata: Mapping[str, np.ndarray]) -> dict:
    """Mean absolute error overall and per stratum (name -> bool mask)."""
    e = np.abs(np.asarray(new, np.float64) - np.asarray(ref, np.float64))
    out = {"all": {"n": int(e.size), "mae": float(e.mean())}}
    for k, m in strata.items():
        if m.any():
            out[k] = {"n": int(m.sum()), "mae": float(e[m].mean())}
    return out
