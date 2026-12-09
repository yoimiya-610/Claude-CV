"""Local extrema detection with physical feature extraction (spec 7.1, 7.3).

Candidates are detected on the background-corrected, smoothed signal of a
single branch.  Every candidate keeps its raw-sample counterpart so that plots
and audit records refer to the measured curve.  A peak is *only* a candidate:
detection says "a peak-shaped signal exists here", never "this is Fc".
"""
from __future__ import annotations

import numpy as np

from ..models import PeakCandidate
from ..numerics import find_peaks, trapezoid as _trapezoid


def _prominence_threshold(cfg, noise_A: float | None) -> float:
    min_prom = cfg.get("peak_detection.min_prominence_A")
    base = 0.0 if min_prom is None else float(min_prom)
    min_snr = float(cfg.get("peak_detection.min_snr"))
    if noise_A is None:
        return base if base > 0 else 0.0
    return max(base, min_snr * noise_A)


def _apply_min_spacing(cands: list[dict], min_distance_V: float | None) -> tuple[list[dict], list[dict]]:
    if not min_distance_V:
        return cands, []
    kept: list[dict] = []
    dropped: list[dict] = []
    for c in sorted(cands, key=lambda d: -d["prominence_A"]):
        if any(abs(c["E_peak_V"] - k["E_peak_V"]) < min_distance_V for k in kept):
            dropped.append(c)
        else:
            kept.append(c)
    kept.sort(key=lambda d: d["E_peak_V"])
    return kept, dropped


def _quadratic_uncertainty(E: np.ndarray, y: np.ndarray, p: int, half_window_V: float,
                           sigma_noise: float | None) -> float | None:
    """Peak-position uncertainty from the local curvature of the native residual."""
    if sigma_noise is None or not np.isfinite(sigma_noise) or sigma_noise <= 0:
        return None
    E0 = E[p]
    sel = np.abs(E - E0) <= half_window_V
    if np.count_nonzero(sel) < 4:
        return None
    x = E[sel] - E0
    yy = y[sel]
    try:
        coef = np.polyfit(x, yy, 2)
    except (np.linalg.LinAlgError, ValueError):
        return None
    a = float(coef[0])
    if a >= 0:
        return None
    return float(np.sqrt(sigma_noise / abs(a)))


def detect_branch_candidates(branch, cfg, cycle_key: int | None) -> list[PeakCandidate]:
    if branch.grid_E is None or branch.smooth_I is None or branch.baseline is None:
        return []
    E = branch.grid_E
    y = branch.smooth_I * branch.sign
    base = branch.baseline
    res = y - base
    noise = branch.noise_A
    step = float(cfg.volts("preprocessing.potential_step_mV"))
    p_min = _prominence_threshold(cfg, noise)
    min_width_V = cfg.volts("peak_detection.min_width_mV")
    min_distance_V = cfg.volts("peak_detection.min_distance_mV")
    edge_V = cfg.volts("peak_detection.edge_exclusion_mV")
    window = cfg.get("peak_detection.absolute_search_window_V")
    max_cands = int(cfg.get("peak_detection.max_candidates_per_branch"))
    exclude_edges = bool(cfg.get("peak_detection.exclude_turning_points"))
    edge_factor = float(cfg.get("peak_detection.edge_warning_factor"))

    raw_cands: list[dict] = []
    for a, b in branch.runs:
        seg_res = res[a:b]
        if not np.any(np.isfinite(seg_res)) or np.all(~np.isfinite(seg_res)):
            continue
        filled = np.where(np.isfinite(seg_res), seg_res, np.nanmin(seg_res[np.isfinite(seg_res)]))
        i0, i1 = a, b
        if exclude_edges:
            # spec 7.1: no searching within the turning-point exclusion zone;
            # cropping (instead of flooring the signal) keeps prominence and
            # width meaningful for the remaining peaks.
            seg_E = E[a:b]
            m = np.flatnonzero((seg_E - seg_E[0] >= edge_V) & (seg_E[-1] - seg_E >= edge_V))
            if m.size < 5:
                continue
            i0, i1 = a + int(m[0]), a + int(m[-1]) + 1
            filled = filled[int(m[0]):int(m[-1]) + 1]
        pk = find_peaks(filled, prominence=p_min)
        for i, p_local in enumerate(pk["peaks"]):
            p = i0 + int(p_local)
            E_pk = float(E[p])
            raw_cands.append({
                "index": p, "E_peak_V": E_pk,
                "prominence_A": float(pk["prominences"][i]),
                "left_ip": float(i0 + pk["left_ips"][i]),
                "right_ip": float(i0 + pk["right_ips"][i]),
                "left_base": int(i0 + pk["left_bases"][i]),
                "right_base": int(i0 + pk["right_bases"][i]),
                "width_pts": float(pk["widths"][i]),
                "crop_lo": i0, "crop_hi": i1,
            })
    raw_cands, dropped = _apply_min_spacing(raw_cands, min_distance_V)

    kept: list[dict] = []
    pruned: list[dict] = []
    for c in raw_cands:
        if window is not None and not (float(window[0]) <= c["E_peak_V"] <= float(window[1])):
            pruned.append(c)
            continue
        if min_width_V is not None and c["width_pts"] * step < min_width_V:
            pruned.append(c)
            continue
        kept.append(c)
    if len(kept) > max_cands:
        kept = sorted(kept, key=lambda d: -d["prominence_A"])[:max_cands]
        kept.sort(key=lambda d: d["E_peak_V"])

    # raw (uncorrected) smoothed signal for cross-checking
    raw_oriented = branch.smooth_I * branch.sign
    raw_peaks = find_peaks(np.where(np.isfinite(raw_oriented), raw_oriented, -np.inf),
                           prominence=max(p_min, 1e-18))["peaks"] if np.any(np.isfinite(raw_oriented)) else []
    raw_peak_E = E[raw_peaks] if len(raw_peaks) else np.zeros(0)
    match_tol = cfg.volts("peak_detection.raw_match_tolerance_mV")
    alt_base = branch.baseline_alt
    scan_rate = branch.scan_rate_V_s

    out: list[PeakCandidate] = []
    for k, c in enumerate(kept, start=1):
        p = c["index"]
        flags: list[str] = []
        notes: list[str] = []
        left_w = max(0.0, (p - c["left_ip"]) * step)
        right_w = max(0.0, (c["right_ip"] - p) * step)
        # edge truncation: close to a turning point / run boundary
        run_a, run_b = _run_bounds(branch.runs, p)
        d_lo = (E[p] - E[run_a]) if run_a is not None else np.inf
        d_hi = (E[run_b] - E[p]) if run_b is not None else np.inf
        half_w = 0.5 * max(left_w, right_w)
        # A peak is truncated when *its own* half-height contour is not reached
        # inside the search region: walking away from the apex the residual must
        # fall below the half-prominence level on both sides.  The test is local
        # to this peak - another feature elsewhere in the branch is irrelevant.
        half_level = res[p] - 0.5 * c["prominence_A"]
        left_seg = res[c["crop_lo"]:p + 1]
        right_seg = res[p:c["crop_hi"]]
        left_cut = not np.any(np.isfinite(left_seg) & (left_seg <= half_level))
        right_cut = not np.any(np.isfinite(right_seg) & (right_seg <= half_level))
        contour_cut = bool(left_cut or right_cut)
        if contour_cut or min(d_lo, d_hi) < edge_V * edge_factor:
            flags.append("EDGE_TRUNCATED")
            notes.append(f"peak lies {min(d_lo, d_hi) * 1000:.1f} mV from the scan boundary "
                         f"(warning zone {edge_V * edge_factor * 1000:.0f} mV); "
                         "prominence and half-height contour may be truncated")
        snr = (c["prominence_A"] / noise) if (noise and noise > 0) else None
        if snr is not None and snr < float(cfg.get("peak_detection.min_snr")):
            flags.append("LOW_SNR")

        # raw-sample correspondence
        raw_idx, raw_E, raw_I = _map_to_raw(branch, E[p], cfg)
        # integration charge (background corrected, trapezoid over the base)
        Q = None
        if scan_rate and scan_rate > 0:
            lo, hi = c["left_base"], c["right_base"] + 1
            seg = res[lo:hi]
            if np.any(np.isfinite(seg)):
                Q = float(_trapezoid(np.where(np.isfinite(seg), seg, 0.0), E[lo:hi]) / scan_rate)
        # curvature-based position uncertainty on native samples
        sigma = None
        if branch.I.size >= 5:
            order = np.argsort(branch.E, kind="stable")
            Eu = branch.E[order]
            Iu = branch.I[order] * branch.sign
            near = np.abs(Eu - E[p]) <= cfg.volts("peak_detection.uncertainty_fit_half_window_mV")
            if np.count_nonzero(near) >= 5:
                j = int(np.argmax(Iu[near]))
                idx_map = np.flatnonzero(near)[j]
                sigma = _quadratic_uncertainty(Eu, Iu, idx_map,
                                               cfg.volts("peak_detection.uncertainty_fit_half_window_mV"),
                                               noise)
        # baseline sensitivity
        alt_shift = None
        alt_change = None
        if alt_base is not None and np.any(np.isfinite(alt_base)):
            res_alt = y - alt_base
            pk_alt = find_peaks(np.where(np.isfinite(res_alt), res_alt, -np.inf), prominence=0)["peaks"]
            if len(pk_alt):
                near_pk = pk_alt[np.abs(E[pk_alt] - E[p]) <= cfg.volts("preprocessing.baseline.sensitivity.position_tolerance_mV")]
                if len(near_pk):
                    q = int(near_pk[np.argmax(res_alt[near_pk])])
                    alt_shift = float(abs(E[q] - E[p]))
                    v0, v1 = res[p], res_alt[q]
                    if v0 and abs(v0) > 0:
                        alt_change = float(abs(v1 - v0) / abs(v0))
        # background domination
        lo, hi = c["left_base"], c["right_base"] + 1
        base_seg = base[lo:hi]
        bg_ratio = None
        if np.any(np.isfinite(base_seg)) and c["prominence_A"] > 0:
            bg_ratio = float(np.nanmax(base_seg) - np.nanmin(base_seg)) / c["prominence_A"]
        in_raw = bool(raw_peak_E.size and np.min(np.abs(raw_peak_E - E[p])) <= match_tol)

        # smoothing stability is filled in by the workflow (multi-window re-run)
        st = branch.smoothing_positions
        stable = None
        if st:
            vals = [abs(v - E[p]) for lst in st.values() for v in lst]
            if vals:
                stable = min(vals) <= cfg.volts("preprocessing.smoothing.position_tolerance_mV")

        out.append(PeakCandidate(
            sample_id=branch.sample_id or branch.branch_id.split("-b")[0],
            candidate_id=f"{branch.branch_id}-c{k}",
            branch=branch.direction,
            branch_id=branch.branch_id,
            cycle_id=cycle_key,
            peak_type="observed",
            E_peak_V=float(E[p]),
            raw_index=int(raw_idx) if raw_idx is not None else None,
            raw_E_V=raw_E,
            raw_I_A=raw_I,
            I_total_A=float(branch.smooth_I[p] * branch.sign),
            baseline_A=float(base[p] * branch.sign) if np.isfinite(base[p]) else None,
            I_res_A=float(res[p] * branch.sign) if np.isfinite(res[p]) else None,
            prominence_A=float(c["prominence_A"]),
            snr=float(snr) if snr is not None else None,
            width_V=float(c["width_pts"] * step),
            left_width_V=float(left_w),
            right_width_V=float(right_w),
            asymmetry=float(right_w / left_w) if left_w > 0 else None,
            Q_C=Q,
            E_uncertainty_V=sigma,
            in_raw_signal=in_raw,
            baseline_alt_shift_V=alt_shift,
            baseline_alt_current_rel_change=alt_change,
            smoothing_stable=stable,
            background_ratio=bg_ratio,
            flags=flags,
            notes=notes,
        ))
    out.sort(key=lambda c: c.E_peak_V)
    for k, c in enumerate(out, start=1):
        c.candidate_id = f"{branch.branch_id}-c{k}"
    branch.pruned_candidates += len(pruned) + len(dropped)
    branch.notes.append(f"{len(out)} candidate(s); {len(pruned) + len(dropped)} pruned")
    return out


def _run_bounds(runs, p: int):
    for a, b in runs:
        if a <= p < b:
            return a, b - 1
    return None, None


def _map_to_raw(branch, E_peak: float, cfg):
    """Return (raw index, observed potential, current) of the closest raw extremum."""
    if branch.raw_indices.size == 0:
        return None, None, None
    half = cfg.volts("peak_detection.raw_refine_half_window_mV")
    sel = np.abs(branch.E - E_peak) <= half
    if not np.any(sel):
        near = int(np.argmin(np.abs(branch.E - E_peak)))
        sel = np.zeros(branch.E.size, bool)
        sel[max(0, near - 1):near + 2] = True
    idx = np.flatnonzero(sel)
    oriented = branch.I[idx] * branch.sign
    j = idx[int(np.argmax(oriented))]
    return int(branch.raw_indices[j]), float(branch.E_obs[j]), float(branch.I[j])
