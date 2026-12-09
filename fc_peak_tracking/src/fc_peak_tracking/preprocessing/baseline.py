"""Background estimation on a single branch (spec 6.4).

The input signal is always oriented so reaction peaks point upward
(``sign * I``).  Every method returns a baseline array on the branch grid and
records which method produced it.  Methods never invent features: where no
valid baseline exists the baseline is NaN and the residual is undefined.
"""
from __future__ import annotations

import numpy as np

from ..numerics import asymmetric_least_squares, find_peaks


def asls_baseline(Eg: np.ndarray, y: np.ndarray, runs, cfg, step_V: float,
                  window_factor: float = 1.0) -> np.ndarray:
    window_V = cfg.volts("preprocessing.baseline.asls.stiffness_window_mV") * window_factor
    lam = float((window_V / max(step_V, 1e-12)) ** 4)
    asym = float(cfg.get("preprocessing.baseline.asls.asymmetry"))
    iters = int(cfg.get("preprocessing.baseline.asls.iterations"))
    out = np.full(Eg.size, np.nan)
    for a, b in runs:
        seg = y[a:b]
        if np.sum(np.isfinite(seg)) < 5:
            continue
        out[a:b] = asymmetric_least_squares(seg, lam, asym, iters)
    return out


def masked_poly_baseline(Eg: np.ndarray, y: np.ndarray, runs, cfg, noise_A: float | None,
                         step_V: float) -> np.ndarray:
    deg = int(cfg.get("preprocessing.baseline.masked_polynomial.degree"))
    factor = float(cfg.get("preprocessing.baseline.masked_polynomial.mask_width_factor"))
    iters = int(cfg.get("preprocessing.baseline.masked_polynomial.iterations"))
    out = np.full(Eg.size, np.nan)
    for a, b in runs:
        seg = y[a:b]
        x = Eg[a:b]
        finite = np.isfinite(seg)
        if finite.sum() <= deg + 1:
            continue
        mask = finite.copy()
        xc = x - np.mean(x)
        scale = np.ptp(x) or 1.0
        xn = xc / scale
        base = np.full(seg.size, np.nan)
        for _ in range(max(1, iters)):
            if mask.sum() <= deg + 1:
                break
            coef = np.polyfit(xn[mask], seg[mask], deg)
            base = np.polyval(coef, xn)
            res = seg - base
            prom = max(3.0 * noise_A, 1e-15) if noise_A else 0.0
            pk = find_peaks(np.where(finite, res, -np.inf), prominence=prom)
            new_mask = finite.copy()
            for k, p in enumerate(pk["peaks"]):
                half = max(pk["widths"][k], 2.0)
                lo = int(np.floor(pk["left_ips"][k] - (factor - 0.5) * half))
                hi = int(np.ceil(pk["right_ips"][k] + (factor - 0.5) * half))
                lo = max(0, lo)
                hi = min(seg.size, hi + 1)
                new_mask[lo:hi] = False
            if np.array_equal(new_mask, mask):
                break
            mask = new_mask
        out[a:b] = base
    return out


def compute_baseline(Eg: np.ndarray, y: np.ndarray, runs, cfg, *, noise_A: float | None,
                     step_V: float, matched_blank: np.ndarray | None = None) -> dict:
    """Return primary and alternative baselines plus provenance."""
    mode = cfg.get("preprocessing.baseline.method")
    enabled = bool(cfg.get("preprocessing.baseline.enabled"))
    prefer_blank = bool(cfg.get("preprocessing.baseline.prefer_matched_blank"))
    result = {"baseline": np.full(Eg.size, np.nan), "method": "none",
              "alt": None, "alt_method": None, "reliable": False, "notes": []}
    if not enabled or mode == "none":
        result["baseline"] = np.zeros(Eg.size)
        result["method"] = "none"
        result["reliable"] = False
        result["notes"].append("baseline disabled: residual equals raw signal, peak currents undefined")
        return result

    alt_method = cfg.get("preprocessing.baseline.sensitivity.alt_method")
    alt_factor = float(cfg.get("preprocessing.baseline.sensitivity.alt_stiffness_factor"))

    def _alt(primary_method: str):
        if alt_method == "none":
            return None, None
        if alt_method == "stiffer_asls":
            if primary_method == "asls":
                return asls_baseline(Eg, y, runs, cfg, step_V, window_factor=alt_factor), "asls_stiffer"
            return asls_baseline(Eg, y, runs, cfg, step_V), "asls"
        return masked_poly_baseline(Eg, y, runs, cfg, noise_A, step_V), "masked_polynomial"

    if matched_blank is not None and prefer_blank:
        result["baseline"] = matched_blank
        result["method"] = "matched_blank"
        result["reliable"] = True
        result["notes"].append("matched blank CV used as background")
        alt, alt_name = _alt("matched_blank")
        result["alt"], result["alt_method"] = alt, alt_name
        return result

    if mode in ("adaptive", "asls"):
        primary = asls_baseline(Eg, y, runs, cfg, step_V)
        method = "asls"
    else:
        primary = masked_poly_baseline(Eg, y, runs, cfg, noise_A, step_V)
        method = "masked_polynomial"
    result.update({"baseline": primary, "method": method,
                   "reliable": bool(np.any(np.isfinite(primary)))})
    alt, alt_name = _alt(method)
    result["alt"], result["alt_method"] = alt, alt_name
    if not result["reliable"]:
        result["notes"].append("baseline could not be estimated on this branch")
    return result
