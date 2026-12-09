"""Local physical feature scores for an oxidation/reduction peak pair (spec 8.2-8.6).

All scores live in [0, 1].  A feature that cannot be computed is *missing*
(``available=False`` with a reason); it is never replaced by a default value,
and missing features cannot raise the score because the effective score is
L_eff = L * q with q the evidence coverage.
"""
from __future__ import annotations

import math

import numpy as np

from ..numerics import centered_cosine  # noqa: F401  (re-exported for tests)


def separation_score(delta_Ep_V: float, cfg) -> float:
    mu = cfg.volts("physical_constraints.peak_separation.expected_mV")
    sigma = cfg.volts("physical_constraints.peak_separation.tolerance_mV")
    if sigma <= 0:
        return 0.0
    z = (delta_Ep_V - mu) / sigma
    return float(math.exp(-0.5 * z * z))


def ratio_score(r: float, cfg) -> float:
    if r is None or not np.isfinite(r) or r <= 0:
        return 0.0
    log_sigma = float(cfg.get("physical_constraints.current_ratio.log_sigma"))
    lr = math.log(r)
    return float(math.exp(-0.5 * (lr / log_sigma) ** 2))


def prominence_score(prominence_A: float, noise_A: float | None, cfg) -> float:
    snr_sat = float(cfg.get("peak_detection.prominence_saturation_snr"))
    if not noise_A or noise_A <= 0:
        return 0.0
    p0 = snr_sat * noise_A
    return float(1.0 - math.exp(-max(prominence_A, 0.0) / p0))


def combine_local(scores: dict, available: dict, cfg) -> tuple[float | None, float, float | None]:
    """Return (L, q, L_eff); L is weighted-mean over available features."""
    w = cfg.local_weights
    total = cfg.local_weight_total
    num = 0.0
    den = 0.0
    for key, weight in w.items():
        if available.get(key):
            num += weight * float(scores.get(key) or 0.0)
            den += weight
    if den <= 0 or total <= 0:
        return None, 0.0, None
    L = num / den
    q = den / total
    return float(L), float(q), float(L * q)


def pair_score(ox, red, ox_branch, red_branch, cfg, meta) -> dict:
    """Compute all local features for one candidate pair."""
    scores: dict = {}
    available: dict = {}
    reasons: dict = {}
    delta = float(ox.E_peak_V - red.E_peak_V)

    scores["peak_separation"] = separation_score(delta, cfg)
    available["peak_separation"] = True

    # current ratio: needs reliable background-corrected currents on both sides
    ratio = None
    min_snr = float(cfg.get("physical_constraints.current_ratio.min_residual_snr"))
    noise_o = ox_branch.noise_A if ox_branch else None
    noise_r = red_branch.noise_A if red_branch else None
    reason = None
    if not ox_branch or not red_branch:
        reason = "branch missing"
    elif not ox_branch.baseline_reliable or not red_branch.baseline_reliable:
        reason = "background baseline unreliable on at least one branch"
    elif ox.I_res_A is None or red.I_res_A is None:
        reason = "background-corrected peak current unavailable"
    elif noise_o is None or noise_r is None:
        reason = "noise estimate unavailable"
    elif abs(ox.I_res_A) < min_snr * noise_o or abs(red.I_res_A) < min_snr * noise_r:
        reason = "background-corrected peak current below noise threshold"
    elif ox.I_res_A <= 0 and ox.branch == "anodic":
        reason = "oxidation residual current has the wrong sign (background over-subtraction?)"
    elif red.I_res_A >= 0 and red.branch == "cathodic":
        reason = "reduction residual current has the wrong sign (background over-subtraction?)"
    else:
        ratio = float(abs(ox.I_res_A) / abs(red.I_res_A))
        scores["current_ratio"] = ratio_score(ratio, cfg)
        available["current_ratio"] = True
    if reason:
        available["current_ratio"] = False
        reasons["current_ratio"] = reason

    # prominence (saturated SNR, both sides)
    sp_o = prominence_score(ox.prominence_A, noise_o, cfg)
    sp_r = prominence_score(red.prominence_A, noise_r, cfg)
    if noise_o and noise_r:
        scores["prominence"] = float(math.sqrt(sp_o * sp_r))
        available["prominence"] = True
    else:
        available["prominence"] = False
        reasons["prominence"] = "noise estimate unavailable"

    # shape
    if ox.shape_score is not None and red.shape_score is not None:
        scores["peak_shape"] = float(math.sqrt(max(ox.shape_score, 0.0) * max(red.shape_score, 0.0)))
        available["peak_shape"] = True
    else:
        available["peak_shape"] = False
        reasons["peak_shape"] = "; ".join(
            r for r in (ox.shape_missing_reason, red.shape_missing_reason) if r) or "shape score unavailable"

    L, q, L_eff = combine_local(scores, available, cfg)
    tau = float(cfg.get("scoring.pair_acceptance_cost"))
    unary = None if L_eff is None else float(cfg.local_weight_total * (L_eff - tau))

    # midpoint uncertainty (half of the combined peak uncertainty)
    u_o = ox.E_uncertainty_V
    u_r = red.E_uncertainty_V
    assumed_u = cfg.volts("global_optimization.unknown_peak_uncertainty_mV")
    assumed = False
    if u_o is None:
        u_o, assumed = assumed_u, True
    if u_r is None:
        u_r, assumed = assumed_u, True
    u_mid = 0.5 * float(math.sqrt(u_o ** 2 + u_r ** 2))
    u_sep = float(math.sqrt(u_o ** 2 + u_r ** 2))

    return {
        "scores": scores,
        "available": available,
        "missing_reasons": reasons,
        "ratio": ratio,
        "L": L,
        "q": q,
        "L_eff": L_eff,
        "unary": unary,
        "u_midpoint_V": u_mid,
        "u_separation_V": u_sep,
        "uncertainty_assumed": assumed,
    }
