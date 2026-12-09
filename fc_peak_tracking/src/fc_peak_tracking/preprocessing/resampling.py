"""Branch preparation: potential-sorted view, duplicate aggregation, uniform grid."""
from __future__ import annotations

import numpy as np

from ..numerics import contiguous_runs, pchip_interp


def sort_branch(E: np.ndarray, I: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (Es, Is, order) sorted by ascending potential (stable)."""
    order = np.argsort(E, kind="stable")
    return E[order], I[order], order


def aggregate_duplicates(E: np.ndarray, I: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average repeated potentials (keeps the result single-valued)."""
    if E.size == 0:
        return E, I
    uniq, inverse = np.unique(E, return_inverse=True)
    if uniq.size == E.size:
        return E, I
    sums = np.bincount(inverse, weights=I, minlength=uniq.size)
    counts = np.bincount(inverse, minlength=uniq.size)
    return uniq, sums / np.maximum(counts, 1)


def build_grid(E: np.ndarray, I: np.ndarray, step_V: float, max_gap_V: float,
               method: str = "linear") -> dict:
    """Interpolate onto a uniform potential grid without crossing large gaps.

    Returns dict with ``E`` (grid), ``I`` (interpolated, NaN outside data or in
    gaps), ``runs`` (list of [start, stop) index runs with finite data),
    ``native_step_V`` (median raw spacing).
    """
    Es, Is, _ = sort_branch(E, I)
    Es, Is = aggregate_duplicates(Es, Is)
    out = {"E": np.zeros(0), "I": np.zeros(0), "runs": [], "native_step_V": None}
    if Es.size < 2:
        return out
    diffs = np.diff(Es)
    diffs = diffs[diffs > 0]
    native_step = float(np.median(diffs)) if diffs.size else step_V
    out["native_step_V"] = native_step
    # split at gaps
    breaks = np.flatnonzero(np.diff(Es) > max_gap_V)
    seg_bounds = []
    start = 0
    for b in breaks:
        seg_bounds.append((start, b + 1))
        start = b + 1
    seg_bounds.append((start, Es.size))
    if not seg_bounds:
        return out
    lo = Es[0]
    hi = Es[-1]
    n = int(np.floor((hi - lo) / step_V + 1e-9)) + 1
    Eg = lo + step_V * np.arange(n)
    Ig = np.full(n, np.nan)
    for (a, b) in seg_bounds:
        if b - a < 2:
            continue
        seg_E = Es[a:b]
        seg_I = Is[a:b]
        if np.all(np.diff(seg_E) <= 0):
            continue
        sel = (Eg >= seg_E[0] - 1e-12) & (Eg <= seg_E[-1] + 1e-12)
        if not np.any(sel):
            continue
        if method == "pchip":
            vals = pchip_interp(seg_E, seg_I, Eg[sel])
        else:
            vals = np.interp(Eg[sel], seg_E, seg_I)
        Ig[sel] = vals
    runs = contiguous_runs(np.isfinite(Ig))
    out["E"] = Eg
    out["I"] = Ig
    out["runs"] = runs
    return out
