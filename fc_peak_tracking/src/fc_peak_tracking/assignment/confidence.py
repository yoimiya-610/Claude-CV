"""Decision rules, confidence levels, abstention and the per-sample record (spec 10)."""
from __future__ import annotations

from .. import __version__
from ..models import (ANODIC, CATHODIC, NULL_STATE, STATUS_ACCEPTED, STATUS_ERROR,
                      STATUS_REJECTED, STATUS_REVIEW, STATUS_SINGLE, clean)
from . import qc


def _pair_view(pair) -> dict:
    if pair is None:
        return {}
    return clean({
        "pair_id": pair.pair_id,
        "E_pa_V": pair.E_pa_V,
        "E_pc_V": pair.E_pc_V,
        "candidate_midpoint_V": pair.midpoint_V,
        "delta_Ep_V": pair.delta_Ep_V,
        "current_ratio": pair.current_ratio,
        "heuristic_score": pair.L,
        "effective_score": pair.L_eff,
        "evidence_coverage": pair.q,
        "feature_scores": pair.scores,
        "feature_available": pair.available,
        "missing_reasons": pair.missing_reasons,
        "peak_uncertainty_V": {"oxidation": pair.u_midpoint_V, "assumed": pair.uncertainty_assumed},
        "notes": list(pair.notes),
    })


def _candidate_view(c) -> dict:
    d = c.to_dict()
    return d


def _blockers(flags, cfg) -> list[str]:
    return [f.code for f in flags if f.severity == "blocker"]


def _margin(local, family, sid: str) -> tuple[float | None, str]:
    if family is not None and family.tracked and sid in family.margins:
        return family.margins.get(sid), "global"
    return local.local_margin, "local"


def _candidate_quality_flags(local, cids, cfg, flags: list) -> None:
    """Flags that belong to specific peaks (background, baseline, smoothing, edge, SNR)."""
    bg_ratio = float(cfg.get("preprocessing.baseline.background_dominated_ratio"))
    pos_tol = cfg.volts("preprocessing.baseline.sensitivity.position_tolerance_mV")
    cur_tol = float(cfg.get("preprocessing.baseline.sensitivity.current_rel_tolerance"))
    cands = []
    for cid in cids:
        c = local.candidate_by_id(cid)
        if c is None:
            continue
        cands.append(c)
        if c.background_ratio is not None and c.background_ratio > bg_ratio:
            flags.append(qc.make("BACKGROUND_DOMINATED",
                                 f"baseline variation across the peak is {c.background_ratio:.2f}x the "
                                 f"prominence (>{bg_ratio:g})", cfg, bg_ratio, [cid]))
        if c.baseline_alt_shift_V is not None and c.baseline_alt_shift_V > pos_tol:
            flags.append(qc.make("BASELINE_SENSITIVE",
                                 f"peak moves {c.baseline_alt_shift_V * 1000:.1f} mV with an alternative "
                                 f"baseline (>{pos_tol * 1000:.1f} mV)", cfg, pos_tol, [cid]))
        elif c.baseline_alt_current_rel_change is not None and c.baseline_alt_current_rel_change > cur_tol:
            flags.append(qc.make("BASELINE_SENSITIVE",
                                 f"peak current changes {c.baseline_alt_current_rel_change:.0%} with an "
                                 f"alternative baseline (>{cur_tol:.0%})", cfg, cur_tol, [cid]))
        if c.smoothing_stable is False:
            flags.append(qc.make("SMOOTHING_SENSITIVE",
                                 "peak position is not stable across smoothing windows", cfg, ids=[cid]))
        if c.peak_type != "observed":
            flags.append(qc.make("SHOULDER_ONLY",
                                 "selected peak is not an observed local extremum", cfg, ids=[cid]))
        if not c.in_raw_signal:
            flags.append(qc.make("BACKGROUND_DOMINATED",
                                 "peak exists only after background subtraction", cfg, ids=[cid]))
    for f in qc.selected_candidate_flags(cands, cfg):
        if not any(x.code == f.code for x in flags):
            flags.append(f)


def _add_overlap_flags(local, cids, cfg, flags: list) -> None:
    for cid in cids:
        c = local.candidate_by_id(cid)
        if c is None:
            continue
        branch = next((b for b in local.branches if b.branch_id == c.branch_id), None)
        if branch and branch.shoulder_hints:
            near = [h for h in branch.shoulder_hints
                    if abs(h["E_V"] - c.E_peak_V) < max(c.width_V or 0.0, 0.05)]
            if near:
                flags.append(qc.make("POSSIBLE_PEAK_OVERLAP",
                                     "derivative suggests a shoulder inside the peak window",
                                     cfg, ids=[cid]))


def _dedupe(flags) -> list:
    seen = {}
    for f in flags:
        if f.code in seen:
            for i in f.candidate_ids:
                if i not in seen[f.code].candidate_ids:
                    seen[f.code].candidate_ids.append(i)
        else:
            seen[f.code] = f
    return list(seen.values())


def finalize_assignment(local, family, cfg, *, extra_flags=None) -> dict:
    """Apply QC, confidence, abstention and calibration eligibility."""
    meta = local.meta
    sid = meta.sample_id
    flags = list(local.sample_flags)
    for f in qc.trace_flags(local, cfg):
        if not any(x.code == f.code for x in flags):
            flags.append(f)
    primary = local.primary_candidates()
    for direction in (ANODIC, CATHODIC):
        for f in qc.candidate_flags([c for c in primary if c.branch == direction], cfg, direction):
            if not any(x.code == f.code for x in flags):
                flags.append(f)
    for f in (extra_flags or []):
        if not any(x.code == f.code for x in flags):
            flags.append(f)

    tracked = bool(family is not None and family.tracked)
    sel_id = NULL_STATE
    if tracked:
        sel_id = family.global_selection.get(sid, NULL_STATE)
    elif local.ok:
        sel_id = local.local_best_id
    if tracked and sel_id != NULL_STATE:
        margin, margin_type = _margin(local, family, sid)
    else:
        margin, margin_type = _margin(local, None, sid)

    if not tracked and local.ok:
        flags.append(qc.make("LOCAL_ONLY", "no usable cross-composition information", cfg))

    if tracked and sid in family.stability:
        vals = {v for v in family.stability[sid].values()}
        if len(vals) > 1:
            flags.append(qc.make(
                "LAMBDA_SENSITIVE",
                "selected state changes with the continuity weight: " +
                ", ".join(f"lambda={k}:{v}" for k, v in family.stability[sid].items()), cfg))

    if not local.ok:
        return _record(local, family, cfg, flags, STATUS_ERROR, "unresolved", None, None, margin,
                       margin_type, decision_reason=f"analysis failed: {local.error}")

    pair = local.pair_by_id(sel_id) if sel_id != NULL_STATE else None
    best_pair = None
    scored = [p for p in local.pairs if p.L_eff is not None]
    if scored:
        best_pair = max(scored, key=lambda p: p.L_eff)
    review_min = float(cfg.get("quality_control.review_min_pair_score"))

    # --- pairwise flags ---------------------------------------------------
    if pair is not None:
        delta_mV = pair.delta_Ep_V * 1000.0
        above = cfg.volts("physical_constraints.peak_separation.review_above_mV") * 1000.0
        below = cfg.volts("physical_constraints.peak_separation.review_below_mV") * 1000.0
        if delta_mV > above:
            flags.append(qc.make("LARGE_PEAK_SEPARATION",
                                 f"delta_Ep {delta_mV:.0f} mV > {above:.0f} mV", cfg, above))
        if delta_mV < below:
            flags.append(qc.make("SMALL_PEAK_SEPARATION",
                                 f"delta_Ep {delta_mV:.0f} mV < {below:.0f} mV", cfg, below))
        _candidate_quality_flags(local, [pair.ox_id, pair.red_id], cfg, flags)

        competitors = [p for p in scored if p.pair_id != pair.pair_id
                       and p.L_eff is not None and pair.L_eff is not None
                       and p.L_eff >= pair.L_eff - float(cfg.get("quality_control.competition_delta"))]
        if competitors:
            min_margin = (float(cfg.get("quality_control.min_global_margin")) if margin_type == "global"
                          else float(cfg.get("quality_control.min_local_margin")))
            if margin is None or margin < min_margin:
                flags.append(qc.make("AMBIGUOUS_ASSIGNMENT",
                                     f"{len(competitors)} competing pair(s) within "
                                     f"{float(cfg.get('quality_control.competition_delta')):.2f} of the selected score",
                                     cfg, ids=[p.pair_id for p in competitors] + [pair.pair_id]))
            flags.append(qc.make("COMPETING_CANDIDATES",
                                 "competition details retained in alternatives", cfg,
                                 ids=[p.pair_id for p in competitors]))
        if local.local_best_id != NULL_STATE and local.local_best_id != pair.pair_id:
            flags.append(qc.make("GLOBAL_LOCAL_DISAGREEMENT",
                                 f"global selection {pair.pair_id} differs from local best "
                                 f"{local.local_best_id}", cfg, ids=[pair.pair_id, local.local_best_id]))

        _add_overlap_flags(local, [pair.ox_id, pair.red_id], cfg, flags)
    # remove internal bookkeeping flag code from public output and deduplicate codes
    flags = _dedupe([f for f in flags if f.code != "COMPETING_CANDIDATES"])

    # --- decision ---------------------------------------------------------
    min_eff = float(cfg.get("quality_control.min_effective_score_for_acceptance"))
    min_cov = float(cfg.get("quality_control.min_evidence_coverage"))
    min_margin = float(cfg.get("quality_control.min_global_margin")) if margin_type == "global" \
        else float(cfg.get("quality_control.min_local_margin"))
    blockers = _blockers(flags, cfg)

    if pair is not None:
        ok_score = pair.L_eff is not None and pair.L_eff >= min_eff
        ok_cov = pair.q >= min_cov
        ok_margin = margin is not None and margin >= min_margin
        if ok_score and ok_cov and ok_margin and not blockers:
            status = STATUS_ACCEPTED
            reason = (f"effective score {pair.L_eff:.3f} >= {min_eff:g}, coverage {pair.q:.2f} >= {min_cov:g}, "
                      f"{margin_type} margin {margin:.3f} >= {min_margin:g}, no blocking QC flags")
        else:
            status = STATUS_REVIEW
            failures = []
            if not ok_score:
                failures.append(f"effective score {pair.L_eff if pair.L_eff is None else round(pair.L_eff, 3)} "
                                f"< {min_eff:g}")
            if not ok_cov:
                failures.append(f"evidence coverage {pair.q:.2f} < {min_cov:g}")
            if not ok_margin:
                failures.append(f"{margin_type} margin {margin} < {min_margin:g}")
            if blockers:
                failures.append("blocking QC flags: " + ", ".join(blockers))
            reason = "automatic acceptance not met: " + "; ".join(failures)
    elif best_pair is not None and best_pair.L_eff is not None and best_pair.L_eff >= review_min:
        pair = best_pair
        status = STATUS_REVIEW
        flags.append(qc.make("AMBIGUOUS_ASSIGNMENT",
                             f"optimum abstains but pair {best_pair.pair_id} reaches the review score "
                             f"{best_pair.L_eff:.3f} >= {review_min:g}", cfg, ids=[best_pair.pair_id]))
        reason = ("abstention retained (no accepted assignment); best pair kept as a tentative "
                  "candidate for review")
    else:
        single, single_dir = _single_peak(local, cfg)
        if single is not None and _single_evidence_blocked(local, single, cfg):
            # the only supporting peak is itself questionable: abstain into review
            flags.append(qc.make("NO_RELIABLE_PAIR",
                                 "single-sided candidate carries blocking evidence; no accepted assignment",
                                 cfg, ids=[single.candidate_id]))
            _candidate_quality_flags(local, [single.candidate_id], cfg, flags)
            _add_overlap_flags(local, [single.candidate_id], cfg, flags)
            flags = _dedupe(flags)
            if any(f.severity == "blocker" for f in flags):
                return _record(local, family, cfg, flags, STATUS_REVIEW, "low", None, single, margin,
                               margin_type,
                               decision_reason="only one side has a candidate and that candidate is "
                                               "flagged; manual review required")
        if single is not None:
            status = STATUS_SINGLE
            reason = (f"only a {single_dir} peak has supporting evidence; no reduction/oxidation partner "
                      "meets the evidence requirements")
            _candidate_quality_flags(local, [single.candidate_id], cfg, flags)
            _add_overlap_flags(local, [single.candidate_id], cfg, flags)
            flags.append(qc.make("MISSING_REDUCTION_PEAK" if single_dir == ANODIC else "MISSING_OXIDATION_PEAK",
                                 f"single {single_dir} peak accepted as diagnostic output", cfg,
                                 ids=[single.candidate_id]))
            return _record(local, family, cfg, flags, status, "low", None, single, margin,
                           margin_type, decision_reason=reason)
        status = STATUS_REJECTED
        reason = ("no pair reaches the review score and no single peak has sufficient support; "
                  "recommend remeasurement with a blank and a wider window")
        flags.append(qc.make("NO_RELIABLE_PAIR", "no reliable Fc/Fc+ pair identified", cfg))

    # confidence level
    if status == STATUS_ACCEPTED:
        hi_eff = float(cfg.get("quality_control.high_confidence.min_effective_score"))
        hi_margin = float(cfg.get("quality_control.high_confidence.min_margin"))
        level = "high" if (pair.L_eff >= hi_eff and margin is not None and margin >= hi_margin) else "medium"
        flags.append(qc.make("HIGH_CONFIDENCE" if level == "high" else "MEDIUM_CONFIDENCE",
                             f"heuristic confidence {level} (not a calibrated probability)", cfg))
    elif status == STATUS_REVIEW:
        level = "medium" if (pair is not None and pair.L_eff is not None and
                             pair.L_eff >= float(cfg.get("quality_control.medium_min_score"))) else "low"
    elif status == STATUS_SINGLE:
        level = "low"
    else:
        level = "unresolved"
    return _record(local, family, cfg, flags, status, level, pair, None, margin, margin_type,
                   decision_reason=reason)


def _single_evidence_blocked(local, cand, cfg) -> bool:
    """A one-sided peak is only reported as ``single_peak`` if its own evidence is clean."""
    scratch: list = []
    _candidate_quality_flags(local, [cand.candidate_id], cfg, scratch)
    return any(f.severity == "blocker" for f in scratch)


def _single_peak(local, cfg):
    min_snr = float(cfg.get("quality_control.single_peak.min_snr"))
    max_sep = cfg.volts("quality_control.single_peak.max_pair_separation_mV")
    primary = local.primary_candidates()
    ox = [c for c in primary if c.branch == ANODIC]
    red = [c for c in primary if c.branch == CATHODIC]
    strong_ox = [c for c in ox if c.snr is not None and c.snr >= min_snr]
    strong_red = [c for c in red if c.snr is not None and c.snr >= min_snr]
    if strong_ox and not strong_red:
        partner_possible = any(abs(c.E_peak_V - o.E_peak_V) <= max_sep for o in strong_ox for c in red)
        if not partner_possible:
            return max(strong_ox, key=lambda c: c.snr), ANODIC
    if strong_red and not strong_ox:
        partner_possible = any(abs(c.E_peak_V - r.E_peak_V) <= max_sep for r in strong_red for c in ox)
        if not partner_possible:
            return max(strong_red, key=lambda c: c.snr), CATHODIC
    if not bool(cfg.get("quality_control.allow_single_peak_output")):
        return None, None
    return None, None


def _record(local, family, cfg, flags, status, level, pair, single, margin, margin_type,
            *, decision_reason: str) -> dict:
    meta = local.meta
    flags = _dedupe(flags)
    blocking = set(cfg.get("quality_control.calibration_blocking_flags"))
    flag_codes = [f.code for f in flags]
    blockers = _blockers(flags, cfg)
    calibration_eligible = status == STATUS_ACCEPTED
    if blocking & set(flag_codes):
        calibration_eligible = False
    if blockers:
        calibration_eligible = False
    midpoint = None
    if pair is not None:
        midpoint = pair.midpoint_V
    e_half = midpoint if (calibration_eligible and status == STATUS_ACCEPTED) else None

    alternatives = []
    for p in sorted(local.pairs, key=lambda q: -(q.L_eff if q.L_eff is not None else -1.0)):
        if pair is not None and p.pair_id == pair.pair_id:
            continue
        if p.L_eff is None:
            continue
        alternatives.append(clean({
            "pair_id": p.pair_id,
            "E_pa_V": p.E_pa_V, "E_pc_V": p.E_pc_V,
            "delta_Ep_V": p.delta_Ep_V, "candidate_midpoint_V": p.midpoint_V,
            "effective_score": p.L_eff, "evidence_coverage": p.q,
            "why_not_selected": _why_not(p, pair),
        }))
        if len(alternatives) >= int(cfg.get("output.max_alternatives")):
            break

    single_view = None
    if single is not None:
        single_view = clean({
            "candidate_id": single.candidate_id, "branch": single.branch,
            "E_V": single.E_peak_V, "snr": single.snr, "prominence_A": single.prominence_A,
            "midpoint_V": None,
        })

    record = {
        "sample_id": meta.sample_id,
        "family_id": meta.family_id,
        "composition_label": meta.composition_label,
        "composition_x": meta.composition_x,
        "composition_basis": meta.composition_basis,
        "algorithm_version": __version__,
        "source_type": meta.source_type,
        "reference_scale": meta.reference_id or "as_exported",
        "assignment_status": status,
        "confidence_level": level,
        "selected_candidate": _pair_view(pair) if pair is not None else None,
        "single_peak_candidate": single_view,
        "E_half_V": e_half,
        "candidate_midpoint_V": midpoint,
        "delta_Ep_V": pair.delta_Ep_V if pair is not None else None,
        "E_pa_V": pair.E_pa_V if pair is not None else None,
        "E_pc_V": pair.E_pc_V if pair is not None else None,
        "calibration_eligible": bool(calibration_eligible),
        "margin": margin,
        "margin_type": margin_type,
        "local_best_pair": local.local_best_id,
        "local_margin": local.local_margin,
        "global_selected": (family.global_selection.get(meta.sample_id)
                            if family is not None and family.tracked else None),
        "alternatives": alternatives,
        "qc_flags": [f.to_dict() for f in flags],
        "blocking_flags": blockers,
        "decision_reason": decision_reason,
        "primary_cycle": local.primary_cycle,
        "primary_cycle_rule": local.primary_cycle_rule,
        "ir_applied": local.ir_applied,
        "ir_note": local.ir_note,
        "temperature_assumed": local.temperature_assumed,
        "temperature_K": meta.temperature_K,
        "scan_rate_V_s": meta.scan_rate_V_s,
        "candidates": [_candidate_view(c) for c in local.candidates],
        "branches": [b.summary() for b in local.branches],
        "nonconventional_pairs": [p.to_dict() for p in local.nonconventional_pairs],
        "pruned_pairs": local.pruned_pairs,
        "diagnostics": local.diagnostics,
        "error": local.error,
    }
    return clean(record)


def _why_not(p, selected) -> str:
    if selected is None:
        return "not selected"
    if p.L_eff is None:
        return "no usable local evidence"
    if selected.L_eff is None:
        return "higher local score unavailable for comparison"
    if p.L_eff < selected.L_eff:
        d = selected.L_eff - p.L_eff
        worst = min((k for k in p.scores if p.available.get(k)),
                    key=lambda k: p.scores[k], default=None)
        return (f"lower effective score by {d:.3f}; weakest available feature: {worst} "
                f"({p.scores.get(worst):.2f})")
    return "equal score; tie broken by fixed candidate id order"
