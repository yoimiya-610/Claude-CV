"""Peak-shape scoring against a theoretical reversible template (spec 8.5).

The template is the numerically simulated reversible one-electron wave at the
same temperature; it is scaled only in width, and the stretch is bounded, so an
arbitrary peak cannot be "explained" by an over-flexible template.  When no
reliable template or window exists the score is missing (never a default 1.0).
"""
from __future__ import annotations

import numpy as np

from ..numerics import centered_cosine, cosine
from ..simulation import reversible_peak_template


def _template(cfg) -> dict | None:
    if cfg.get("physical_constraints.peak_shape.template") != "theoretical_reversible":
        return None
    T = cfg.get("physical_constraints.temperature_K_default")
    n = int(cfg.get("physical_constraints.electron_number"))
    lead = float(cfg.get("physical_constraints.peak_shape.leading_window_mV")) / 1000.0
    trail = float(cfg.get("physical_constraints.peak_shape.trailing_window_mV")) / 1000.0
    return reversible_peak_template(T, n, lead, trail)


def _fwhm(s: np.ndarray, v: np.ndarray) -> float:
    pk = int(np.argmax(v))
    half = 0.5 * v[pk]
    left = s[pk]
    for i in range(pk, 0, -1):
        if v[i - 1] <= half:
            left = float(np.interp(half, [v[i - 1], v[i]], [s[i - 1], s[i]]))
            break
    right = s[pk]
    for i in range(pk, s.size - 1):
        if v[i + 1] <= half:
            right = float(np.interp(half, [v[i + 1], v[i]], [s[i + 1], s[i]]))
            break
    return max(right - left, 1e-9)


def shape_score(branch, cand, cfg) -> tuple[float | None, float | None, str | None]:
    """Return (score, width stretch, missing reason)."""
    tpl = _template(cfg)
    if tpl is None:
        return None, None, "shape template disabled or unavailable"
    if cand.width_V is None or cand.width_V <= 0:
        return None, None, "peak width unavailable"
    lead = float(cfg.get("physical_constraints.peak_shape.leading_window_mV")) / 1000.0
    trail = float(cfg.get("physical_constraints.peak_shape.trailing_window_mV")) / 1000.0
    s_grid = np.linspace(-lead, trail, 121)
    direction = 1.0 if branch.direction == "anodic" else -1.0
    E_query = cand.E_peak_V + direction * s_grid
    Eg = branch.grid_E
    y = np.where(np.isfinite(branch.smooth_I), branch.smooth_I, np.nan) * branch.sign - branch.baseline
    finite = np.isfinite(Eg) & np.isfinite(y)
    if finite.sum() < 10:
        return None, None, "insufficient residual signal for shape window"
    lo, hi = float(np.min(Eg[finite])), float(np.max(Eg[finite]))
    inside = (E_query >= lo) & (E_query <= hi)
    frac = float(np.mean(inside))
    min_frac = float(cfg.get("physical_constraints.peak_shape.min_window_fraction"))
    if frac < min_frac:
        return None, None, f"only {frac:.0%} of the shape window lies inside the branch"
    measured = np.interp(E_query[inside], Eg[finite], y[finite])
    s_in = s_grid[inside]
    tpl_w = _fwhm(tpl["s_V"], tpl["I"])
    sigma0 = cand.width_V / tpl_w
    max_stretch = float(cfg.get("physical_constraints.peak_shape.max_width_stretch"))
    steps = int(cfg.get("physical_constraints.peak_shape.stretch_steps"))
    mode = cfg.get("physical_constraints.peak_shape.similarity")
    best = (-1.0, 1.0)
    for k in np.linspace(1.0 / max_stretch, max_stretch, steps):
        sigma = sigma0 * float(k)
        tmpl_vals = np.interp(s_in / sigma, tpl["s_V"], tpl["I"])
        sim = centered_cosine(measured, tmpl_vals) if mode == "centered_cosine" else cosine(measured, tmpl_vals)
        if sim > best[0]:
            best = (sim, float(k))
    if best[0] < 0:
        return None, None, "template similarity could not be evaluated"
    return float(best[0]), float(best[1]), None
