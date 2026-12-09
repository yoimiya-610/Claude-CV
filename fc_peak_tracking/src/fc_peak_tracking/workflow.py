"""End-to-end workflow: one CV -> local result; one family -> global tracking.

Public interfaces (spec 13.2):
    analyze_cv(trace, config, blank=None) -> LocalResult
    track_family(local_results, composition, config) -> FamilyResult
    finalize_assignment(local_result, global_result, config) -> dict
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .assignment import confidence as conf
from .assignment import qc
from .assignment.pairing import build_pairs
from .assignment.tracking import build_stages, solve
from .detection.extrema import detect_branch_candidates
from .detection.features import shape_score
from .detection.shoulders import shoulder_hints
from .assignment.confidence import finalize_assignment  # noqa: F401  (public interface)
from .models import (ANODIC, CATHODIC, NULL_STATE, QCFlag, Branch, CVTrace, LocalResult,
                     STATUS_ERROR)
from .numerics import find_peaks, savgol_filter
from .preprocessing.baseline import compute_baseline
from .preprocessing.cycles import build_branches, group_cycles, segment_branches
from .preprocessing.ir_correction import apply_ir_correction
from .preprocessing.noise import estimate_noise
from .preprocessing.resampling import build_grid


@dataclass
class FamilyResult:
    family_id: str
    members: list = field(default_factory=list)          # sample ids in stage order
    global_selection: dict = field(default_factory=dict)  # sample -> pair id or NULL
    margins: dict = field(default_factory=dict)
    local_best: dict = field(default_factory=dict)
    stability: dict = field(default_factory=dict)
    objective: float | None = None
    tracked: bool = False
    notes: list = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)


def _window_points(window_V: float, step_V: float, polyorder: int, n: int) -> int:
    if n <= 2:
        return 0
    pts = int(round(window_V / max(step_V, 1e-12)))
    if pts % 2 == 0:
        pts += 1
    pts = max(pts, polyorder + 2 if (polyorder + 2) % 2 == 1 else polyorder + 3)
    if pts > (n if n % 2 == 1 else n - 1):
        pts = n if n % 2 == 1 else n - 1
    if pts <= polyorder:
        return 0
    return pts


def validate_trace(trace: CVTrace) -> list[str]:
    problems = []
    if len(trace) < 10:
        problems.append(f"only {len(trace)} samples")
    if not np.all(np.isfinite(trace.potential_V)):
        problems.append("non-finite potential values")
    if not np.all(np.isfinite(trace.current_A)):
        problems.append("non-finite current values")
    if trace.time_s is not None and len(trace.time_s) == len(trace):
        d = np.diff(trace.time_s)
        if np.any(d < 0):
            problems.append("time column is not monotonic")
    if len(trace) > 1:
        dup = int(np.sum(np.diff(trace.potential_V) == 0))
        if dup > 0.5 * len(trace):
            problems.append("potential is constant for most of the trace")
    return problems


def _blank_grid_for(branch: Branch, blank_branches: list, cfg) -> np.ndarray | None:
    """Interpolate a matched blank branch onto this branch's potential grid."""
    if branch.grid_E is None:
        return None
    best = None
    best_cov = 0.0
    for bb in blank_branches:
        if bb.direction != branch.direction or bb.grid_E is None:
            continue
        lo = max(np.min(branch.grid_E), np.min(bb.grid_E))
        hi = min(np.max(branch.grid_E), np.max(bb.grid_E))
        if hi <= lo:
            continue
        cov = (hi - lo) / max(np.ptp(branch.grid_E), 1e-12)
        if cov > best_cov:
            best_cov = cov
            best = bb
    if best is None or best_cov < 0.8:
        return None
    if branch.scan_rate_V_s and best.scan_rate_V_s and \
            abs(branch.scan_rate_V_s - best.scan_rate_V_s) > 1e-9:
        return None
    finite = np.isfinite(best.grid_I)
    if np.count_nonzero(finite) < 5:
        return None
    blank = np.interp(branch.grid_E, best.grid_E[finite], best.grid_I[finite])
    return blank * branch.sign


def _prepare_branch(branch: Branch, cfg, blank_branches: list | None = None) -> None:
    step = float(cfg.volts("preprocessing.potential_step_mV"))
    method = cfg.get("preprocessing.interpolation")
    max_gap = cfg.volts("preprocessing.max_gap_mV")
    grid = build_grid(branch.E, branch.I, step, max_gap, method)
    branch.grid_E = grid["E"]
    branch.runs = grid["runs"]
    branch.native_step_V = grid["native_step_V"]
    if grid["E"].size == 0:
        branch.notes.append("resampling produced an empty grid")
        return
    branch.grid_I = grid["I"]
    n = grid["E"].size
    smooth_cfg = cfg.get("preprocessing.smoothing")
    poly = int(smooth_cfg["polyorder"])
    enabled = bool(smooth_cfg["enabled"])
    pts = _window_points(cfg.volts("preprocessing.smoothing.window_mV"), step, poly, n)
    branch.smooth_I = savgol_filter(grid["I"], pts, poly) if (enabled and pts > 0) else grid["I"].copy()
    if enabled and pts <= poly:
        branch.notes.append("branch too short for the configured smoothing window; smoothed with a "
                            f"shorter window ({pts} points)")

    noise = estimate_noise(branch.I, cfg, source_type=branch.__dict__.get("source_type") or "",
                           current_range_A=float(np.ptp(branch.I)) if branch.I.size else 0.0)
    branch.noise_A = noise["sigma_A"]
    branch.noise_reliable = noise["reliable"]
    branch.noise_basis = noise["basis"]
    branch.notes.extend(noise["notes"])

    base = compute_baseline(grid["E"], branch.smooth_I * branch.sign, grid["runs"], cfg,
                            noise_A=branch.noise_A, step_V=step,
                            matched_blank=_blank_grid_for(branch, blank_branches or [], cfg)
                            if blank_branches else None)
    branch.baseline = base["baseline"]
    branch.baseline_method = base["method"]
    branch.baseline_alt = base["alt"]
    branch.baseline_alt_method = base["alt_method"]
    branch.baseline_reliable = bool(base["reliable"])
    branch.notes.extend(base["notes"])

    # smoothing sensitivity: positions of the strongest peaks under other windows
    for w in cfg.get("preprocessing.smoothing.sensitivity_windows_mV"):
        p2 = _window_points(float(w) / 1000.0, step, poly, n)
        if p2 <= poly:
            continue
        sm = savgol_filter(grid["I"], p2, poly)
        res = sm * branch.sign - branch.baseline
        pk = find_peaks(np.where(np.isfinite(res), res, -np.inf), prominence=0)["peaks"]
        branch.smoothing_positions[f"{float(w):g}mV"] = [float(grid["E"][p]) for p in pk]

    branch.shoulder_hints = shoulder_hints(branch, cfg)


def analyze_cv(trace: CVTrace, cfg, *, blank: CVTrace | None = None) -> LocalResult:
    meta = trace.meta
    result = LocalResult(meta=meta, ok=True, trace=trace,
                         temperature_assumed=meta.temperature_K is None)
    problems = validate_trace(trace)
    if problems:
        result.ok = False
        result.error = "; ".join(problems)
        return result

    E_corr, ir_applied, ir_note = apply_ir_correction(trace, cfg)
    result.ir_applied = ir_applied
    result.ir_note = ir_note

    seg = segment_branches(trace.potential_V, cfg)
    branches = build_branches(trace, seg, E_corr, cfg)
    for b in branches:
        b.sample_id = meta.sample_id
        b.scan_rate_V_s = meta.scan_rate_V_s
        b.__dict__["source_type"] = meta.source_type
    if not branches:
        result.ok = False
        result.error = "no monotonic scan branch could be identified"
        result.diagnostics["segmentation_notes"] = seg.notes
        return result

    notes: list[str] = []
    branches = group_cycles(branches, cfg, source_type=meta.source_type, notes=notes)
    result.branches = branches
    cycles: dict = {}
    for b in branches:
        if b.cycle_key is None:
            continue
        cycles.setdefault(b.cycle_key, {"anodic": None, "cathodic": None})
        key = ANODIC if b.direction == ANODIC else CATHODIC
        if cycles[b.cycle_key][key] is None:
            cycles[b.cycle_key][key] = b
    result.cycles = cycles

    # cycles whose branches are partial are flagged, not silently completed
    win = max((b.span_V for b in branches), default=0.0)
    frac = float(cfg.get("preprocessing.direction.partial_branch_fraction"))
    for b in branches:
        b.partial = win > 0 and b.span_V < frac * win
        if b.partial and b.cycle_key is not None:
            notes.append(f"branch {b.branch_id} is a partial sweep of the window")

    complete = [k for k, v in cycles.items() if v["anodic"] is not None and v["cathodic"] is not None]
    rule = cfg.get("preprocessing.primary_cycle_rule")
    chosen = None
    if rule == "configured":
        chosen = cfg.get("preprocessing.selected_cycle")
        if chosen not in complete:
            notes.append(f"configured cycle {chosen} is not a complete cycle; falling back")
            chosen = None
    if chosen is None and complete:
        chosen = complete[0] if rule == "first_complete" else complete[-1]
    result.primary_cycle = chosen
    result.primary_cycle_rule = rule

    blank_branches = []
    if blank is not None and not problems:
        bseg = segment_branches(blank.potential_V, cfg)
        blank_branches = build_branches(blank, bseg, blank.potential_V, cfg)
        for bb in blank_branches:
            bb.scan_rate_V_s = blank.meta.scan_rate_V_s
            _prepare_branch(bb, cfg)

    primary_ids = []
    if chosen is not None:
        primary_ids = [b.branch_id for b in branches if b.cycle_key == chosen
                       and b.direction in (ANODIC, CATHODIC)]
    # only the primary cycle is fully analysed; other cycles are summarised
    for b in branches:
        if chosen is not None and b.cycle_key != chosen:
            continue
        _prepare_branch(b, cfg, blank_branches)

    branches_by_id = {b.branch_id: b for b in branches}
    for b in branches:
        if chosen is not None and b.cycle_key != chosen:
            continue
        cands = detect_branch_candidates(b, cfg, b.cycle_key)
        for c in cands:
            s, stretch, reason = shape_score(b, c, cfg)
            c.shape_score, c.shape_width_stretch, c.shape_missing_reason = s, stretch, reason
            if not b.baseline_reliable:
                c.I_res_A = None
                c.notes.append("residual current suppressed: baseline unreliable")
        result.candidates.extend(cands)

    ox = [c for c in result.candidates if c.branch == ANODIC]
    red = [c for c in result.candidates if c.branch == CATHODIC]
    pairs, nonconv, pruned = build_pairs(ox, red, branches_by_id, cfg, meta.sample_id, chosen)
    result.pairs = pairs
    result.nonconventional_pairs = nonconv
    result.pruned_pairs = pruned

    if pairs:
        ranked = sorted(pairs, key=lambda p: -(p.L_eff if p.L_eff is not None else -1.0))
        result.local_best_id = ranked[0].pair_id if ranked[0].L_eff is not None else NULL_STATE
        second = None
        for p in ranked[1:]:
            if p.L_eff is not None:
                second = p.L_eff
                break
        tau = float(cfg.get("scoring.pair_acceptance_cost"))
        alternative = max(second, tau) if second is not None else tau
        if ranked[0].L_eff is not None:
            result.local_margin = float(ranked[0].L_eff - alternative)
    else:
        result.local_best_id = NULL_STATE
        result.local_margin = None

    result.diagnostics["segmentation_notes"] = seg.notes
    result.diagnostics["cycle_notes"] = notes
    result.diagnostics["n_branches"] = len(branches)
    result.diagnostics["n_cycles"] = len(cycles)
    result.sample_flags.extend(qc.trace_flags(result, cfg))
    return result


def track_family(local_results: list[LocalResult], composition: dict | None, cfg) -> FamilyResult:
    """Run the cross-composition DP for one family (or report why it cannot run)."""
    fam = None
    for r in local_results:
        if r.meta.family_id:
            fam = r.meta.family_id
            break
    fr = FamilyResult(family_id=fam or "unassigned")
    usable = [r for r in local_results if r.ok]
    if not cfg.get("global_optimization.enabled"):
        fr.notes.append("global optimisation disabled by configuration")
        return fr
    xs = [r.meta.composition_x for r in usable]
    if any(x is None for x in xs) or len(usable) < 2:
        fr.notes.append("composition values missing or family too small: local model only")
        return fr
    bases = {r.meta.composition_basis for r in usable if r.meta.composition_basis}
    if len(bases) > 1:
        fr.notes.append(f"mixed composition bases {sorted(bases)}: global tracking skipped")
        return fr
    order = sorted(range(len(usable)), key=lambda i: (usable[i].meta.composition_x, usable[i].meta.sample_id))
    ordered = [usable[i] for i in order]
    entries = [{"sample_id": r.meta.sample_id, "x": r.meta.composition_x, "pairs": r.pairs} for r in ordered]
    stages = build_stages(entries)
    seen = {}
    for k, r in enumerate(ordered):
        key = round(float(r.meta.composition_x), 9)
        seen.setdefault(key, []).append(r.meta.sample_id)
    for key, ids in seen.items():
        if len(ids) > 1:
            fr.notes.append(f"replicate compositions x={key}: {ids} (d_x = 0, repeatability not tested)")
    res = solve(stages, cfg)
    fr.tracked = True
    fr.members = [r.meta.sample_id for r in ordered]
    fr.global_selection = {sid: sel for sid, sel in zip(fr.members, res["selected_ids"])}
    fr.margins = {sid: res["margins"].get(sel) for sid, sel in fr.global_selection.items()}
    fr.local_best = {r.meta.sample_id: r.local_best_id for r in ordered}
    fr.objective = res["J"]
    fr.diagnostics["n_states"] = [len(s) for s in stages]

    # lambda sensitivity: does the chosen state survive a change of continuity weight?
    stability = {}
    for lam in cfg.get("global_optimization.stability_lambdas"):
        r2 = solve(stages, cfg, lam=float(lam))
        for sid, sel in zip(fr.members, r2["selected_ids"]):
            stability.setdefault(sid, {})[f"{float(lam):g}"] = sel
    fr.stability = stability
    return fr


def composition_outlier_flags(ordered_results: list[LocalResult], family: FamilyResult, cfg) -> dict:
    """COMPOSITION_OUTLIER when a high-quality pair deviates from *all* its neighbours.

    The deviation is judged with the same normalised residual used by the global
    transition term, so a real discontinuity that the penalty already tolerates
    is not flagged.  Deviating candidates are never deleted (spec 9.5).
    """
    import math

    flags = {}
    if family is None or not family.tracked:
        return flags
    by_id = {r.meta.sample_id: r for r in ordered_results}
    ordered = [r for r in ordered_results if r.meta.sample_id in family.members]
    ordered.sort(key=lambda r: r.meta.composition_x)
    z_thr = float(cfg.get("global_optimization.outlier_z"))
    for i, r in enumerate(ordered):
        sel = family.global_selection.get(r.meta.sample_id)
        pair = r.pair_by_id(sel) if sel and sel != NULL_STATE else None
        if pair is None:
            continue
        mid_floor = cfg.volts("global_optimization.midpoint_floor_mV")
        mid_scale = cfg.volts("global_optimization.midpoint_scale_mV_per_fraction")
        neighbour_z = []
        for j in (i - 1, i + 1):
            if not (0 <= j < len(ordered)):
                continue
            o = ordered[j]
            osel = family.global_selection.get(o.meta.sample_id)
            opair = o.pair_by_id(osel) if osel and osel != NULL_STATE else None
            if opair is None:
                continue
            dx = abs(float(o.meta.composition_x) - float(r.meta.composition_x))
            den = math.sqrt(mid_floor ** 2 + (mid_scale * dx) ** 2 +
                            (pair.u_midpoint_V or 0) ** 2 + (opair.u_midpoint_V or 0) ** 2)
            if den <= 0:
                continue
            neighbour_z.append(abs(pair.midpoint_V - opair.midpoint_V) / den)
        if neighbour_z and min(neighbour_z) > z_thr:
            flags[r.meta.sample_id] = qc.make(
                "COMPOSITION_OUTLIER",
                f"midpoint deviates from every neighbour by more than {z_thr:g} normalised units "
                f"(min |z| = {min(neighbour_z):.2f})",
                cfg, z_thr, ids=[pair.pair_id])
    return flags


def family_groups(local_results: list[LocalResult]) -> dict:
    groups: dict = {}
    for r in local_results:
        key = r.meta.family_id or f"sample:{r.meta.sample_id}"
        groups.setdefault(key, []).append(r)
    return groups
