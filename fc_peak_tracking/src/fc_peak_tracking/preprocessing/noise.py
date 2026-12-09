"""Noise estimation from native samples and the fallback hierarchy.

sigma_hat = 1.4826 * median(|r - median(r)|) of the residual r.
Using second differences of native samples removes most of the smooth signal
slope; the factor 1/sqrt(6) converts the second-difference MAD back to a
per-sample noise estimate for white noise.
"""
from __future__ import annotations

import numpy as np

from ..numerics import mad_sigma


def estimate_noise(I_raw: np.ndarray, cfg, *, source_type: str,
                   current_range_A: float) -> dict:
    est = cfg.get("preprocessing.noise.estimator")
    min_points = int(cfg.get("preprocessing.noise.min_points"))
    floor = cfg.get("preprocessing.noise.noise_floor_A")
    rel_floor = float(cfg.get("preprocessing.noise.diagnostic_relative_floor"))
    trust_pdf = bool(cfg.get("preprocessing.noise.trust_pdf_vector_noise"))

    I = np.asarray(I_raw, float)
    I = I[np.isfinite(I)]
    result = {"sigma_A": None, "reliable": False, "basis": None,
              "notes": [], "raw_sigma_A": None, "n_points": int(I.size)}
    sigma = None
    if I.size >= max(min_points, 3):
        if est == "second_difference":
            r = np.diff(I, n=2)
            val = mad_sigma(r) / np.sqrt(6.0)
        else:
            r = np.diff(I)
            val = mad_sigma(r) / np.sqrt(2.0)
        if np.isfinite(val) and val > 0:
            sigma = float(val)
            result["raw_sigma_A"] = sigma
        else:
            result["notes"].append("MAD of detrended residual is zero or invalid")
    else:
        result["notes"].append(f"too few samples ({I.size} < {min_points}) for a noise estimate")

    basis = "residual_mad"
    reliable = sigma is not None
    if source_type == "pdf_vector" and not trust_pdf:
        reliable = False
        result["notes"].append("PDF vector geometry: residual scatter is digitisation precision, "
                               "not instrument noise")
        basis = "digitised_vector_geometry"
    if sigma is None:
        if floor is not None:
            sigma = float(floor)
            basis = "instrument_floor"
            reliable = True
            result["notes"].append(f"using configured instrument noise floor {sigma:g} A")
        else:
            span = float(np.nanmax(I) - np.nanmin(I)) if I.size else 0.0
            sigma = rel_floor * span if span > 0 else rel_floor
            basis = "diagnostic_relative_floor"
            reliable = False
            result["notes"].append("no valid noise estimate and no instrument floor: diagnostic floor "
                                   f"{sigma:g} A used, candidates may not be auto-accepted")
    elif floor is not None:
        sigma = max(sigma, float(floor))
        basis = "residual_mad_with_floor"
    result.update({"sigma_A": float(sigma), "reliable": bool(reliable), "basis": basis})
    return result
