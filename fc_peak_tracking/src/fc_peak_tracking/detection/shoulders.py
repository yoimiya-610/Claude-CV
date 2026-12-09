"""Shoulder detection (P3 placeholder that does not fake results).

Spec 7.2: a shoulder has no local extremum, so it can only be proposed through
derivative evidence and, in the full version, model fitting.  This module only
produces *hints* (potential regions where the slope flattens without reversing)
for human review and for overlap flags.  It deliberately returns no fitted
candidates in v0.1: ``detect_shoulder_peaks`` is honoured as "report hints",
and the P3 fitting module is not implemented rather than faked.
"""
from __future__ import annotations

import numpy as np

from ..numerics import find_peaks


def shoulder_hints(branch, cfg) -> list[dict]:
    if not bool(cfg.get("peak_detection.detect_shoulder_peaks")):
        return []
    if branch.grid_E is None or branch.smooth_I is None or branch.baseline is None:
        return []
    min_snr = float(cfg.get("peak_detection.shoulder_min_snr"))
    dev = np.abs(branch.smooth_I - branch.baseline)
    if branch.noise_A and branch.noise_A > 0 and np.any(np.isfinite(dev)):
        if float(np.nanmax(dev)) / branch.noise_A < min_snr:
            return []
    E = branch.grid_E
    y = branch.smooth_I * branch.sign - branch.baseline
    finite = np.isfinite(y)
    if np.count_nonzero(finite) < 20:
        return []
    d = np.gradient(np.where(finite, y, np.nan), E)
    d = np.where(np.isfinite(d), d, 0.0)
    absd = np.abs(d)
    scale = float(np.nanmax(absd))
    if scale <= 0:
        return []
    minima = find_peaks(-absd, prominence=0.02 * scale)["peaks"]
    hints = []
    for p in minima:
        ratio = absd[p] / scale
        if ratio > 0.2:
            continue
        # a shoulder sits between two steeper stretches of the same sign
        lo = max(0, p - 15)
        hi = min(len(d), p + 15)
        if np.all(d[lo:hi] >= 0) or np.all(d[lo:hi] <= 0):
            hints.append({
                "E_V": float(E[p]),
                "slope_ratio": float(ratio),
                "note": "slope plateau without reversal: possible shoulder or overlapping peak",
                "fitted_candidate": False,
            })
    return hints
