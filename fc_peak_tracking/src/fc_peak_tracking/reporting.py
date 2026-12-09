"""Output protocol (spec 13.3): CSV / JSON tables, audit trail, human reports."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .models import STATUS_ACCEPTED, STATUS_ERROR, STATUS_REJECTED, STATUS_REVIEW, STATUS_SINGLE, clean


def _json_dump(path: Path, obj) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(clean(obj), fh, indent=2, ensure_ascii=False, allow_nan=False)


def write_summary(outdir: Path, records: list[dict], cfg, provenance: dict) -> Path:
    rows = []
    for r in records:
        sel = r.get("selected_candidate") or {}
        rows.append({
            "sample_id": r["sample_id"],
            "family_id": r["family_id"],
            "composition_label": r["composition_label"],
            "composition_x": r["composition_x"],
            "assignment_status": r["assignment_status"],
            "confidence_level": r["confidence_level"],
            "E_pa_V": r.get("E_pa_V"),
            "E_pc_V": r.get("E_pc_V"),
            "E_half_V": r.get("E_half_V"),
            "candidate_midpoint_V": r.get("candidate_midpoint_V"),
            "delta_Ep_V": r.get("delta_Ep_V"),
            "heuristic_score": sel.get("heuristic_score"),
            "effective_score": sel.get("effective_score"),
            "evidence_coverage": sel.get("evidence_coverage"),
            "margin": r.get("margin"),
            "margin_type": r.get("margin_type"),
            "calibration_eligible": r.get("calibration_eligible"),
            "reference_scale": r.get("reference_scale"),
            "primary_cycle": r.get("primary_cycle"),
            "qc_flags": ";".join(f["code"] for f in r.get("qc_flags", [])),
            "decision_reason": r.get("decision_reason"),
            "algorithm_version": r.get("algorithm_version"),
            "config_hash": provenance.get("config_hash"),
        })
    df = pd.DataFrame(rows)
    path = outdir / "summary.csv"
    df.to_csv(path, index=False)
    return path


def write_peak_candidates(outdir: Path, records: list[dict]) -> Path:
    rows = []
    for r in records:
        for c in r.get("candidates", []):
            rows.append({
                "sample_id": r["sample_id"], "candidate_id": c["candidate_id"],
                "branch": c["branch"], "cycle_id": c["cycle_id"], "peak_type": c["peak_type"],
                "E_peak_V": c["E_peak_V"], "raw_index": c["raw_index"], "raw_E_V": c["raw_E_V"],
                "raw_I_A": c["raw_I_A"], "I_total_A": c["I_total_A"], "baseline_A": c["baseline_A"],
                "I_res_A": c["I_res_A"], "prominence_A": c["prominence_A"], "snr": c["snr"],
                "width_V": c["width_V"], "left_width_V": c["left_width_V"],
                "right_width_V": c["right_width_V"], "asymmetry": c["asymmetry"],
                "shape_score": c["shape_score"], "shape_width_stretch": c["shape_width_stretch"],
                "shape_missing_reason": c["shape_missing_reason"], "Q_C": c["Q_C"],
                "E_uncertainty_V": c["E_uncertainty_V"], "in_raw_signal": c["in_raw_signal"],
                "baseline_alt_shift_V": c["baseline_alt_shift_V"],
                "baseline_alt_current_rel_change": c["baseline_alt_current_rel_change"],
                "smoothing_stable": c["smoothing_stable"], "background_ratio": c["background_ratio"],
                "flags": ";".join(c["flags"]), "notes": " | ".join(c["notes"]),
            })
    df = pd.DataFrame(rows)
    path = outdir / "peak_candidates.csv"
    df.to_csv(path, index=False)
    return path


def write_pair_candidates(outdir: Path, records: list[dict]) -> Path:
    rows = []
    for r in records:
        for p in r.get("_pairs_all", []):
            rows.append({
                "sample_id": r["sample_id"], "pair_id": p["pair_id"], "ox_id": p["ox_id"],
                "red_id": p["red_id"], "cycle_id": p["cycle_id"], "conventional": p["conventional"],
                "E_pa_V": p["E_pa_V"], "E_pc_V": p["E_pc_V"], "delta_Ep_V": p["delta_Ep_V"],
                "midpoint_V": p["midpoint_V"],
                "S_separation": p["scores"].get("peak_separation"),
                "S_ratio": p["scores"].get("current_ratio"),
                "S_shape": p["scores"].get("peak_shape"),
                "S_prominence": p["scores"].get("prominence"),
                "current_ratio": p["current_ratio"],
                "L": p["L"], "q": p["q"], "L_eff": p["L_eff"], "unary": p["unary"],
                "rank": p["rank"],
                "missing": ";".join(f"{k}:{v}" for k, v in p["missing_reasons"].items()),
                "notes": " | ".join(p["notes"]),
            })
    df = pd.DataFrame(rows)
    path = outdir / "pair_candidates.csv"
    df.to_csv(path, index=False)
    return path


def write_json_outputs(outdir: Path, records: list[dict], families: list, provenance: dict,
                       cfg, log_lines: list[str]) -> dict:
    _json_dump(outdir / "results.json", {"provenance": provenance, "samples": records})
    _json_dump(outdir / "qc_report.json", {
        "provenance": provenance,
        "per_sample": [{"sample_id": r["sample_id"], "status": r["assignment_status"],
                        "blocking_flags": r.get("blocking_flags", []),
                        "flags": r.get("qc_flags", [])} for r in records],
        "flag_counts": _flag_counts(records),
    })
    paths = {
        "results": str(outdir / "results.json"),
        "qc_report": str(outdir / "qc_report.json"),
        "global_paths": str(outdir / "global_paths.json"),
        "config_snapshot": str(outdir / "config_snapshot.yaml"),
        "processing_log": str(outdir / "processing_log.txt"),
    }
    _json_dump(outdir / "global_paths.json", {"provenance": provenance, "families": families})
    (outdir / "config_snapshot.yaml").write_text(cfg.to_yaml(), encoding="utf-8")
    (outdir / "processing_log.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return paths


def _flag_counts(records: list[dict]) -> dict:
    counts: dict = {}
    for r in records:
        for f in r.get("qc_flags", []):
            counts[f["code"]] = counts.get(f["code"], 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def write_markdown_reports(outdir: Path, records: list[dict], families: list, cfg,
                           provenance: dict) -> dict:
    """Human-readable assignment evidence and anomaly report."""
    lines = ["# Fc/Fc⁺ peak assignment report", "",
             f"Algorithm: PG-RPT {cfg.get('algorithm.version')}  |  config hash "
             f"`{provenance['config_hash'][:16]}`", "",
             "All numeric scores are **initial heuristic parameters** and are not calibrated "
             "probabilities. `accepted` means 'internal consistency with a reversible one-electron "
             "pair under this configuration', not chemical proof.", ""]
    counts: dict = {}
    for r in records:
        counts[r["assignment_status"]] = counts.get(r["assignment_status"], 0) + 1
    lines.append("Status counts: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    lines.append("")
    for r in records:
        lines.append(f"## {r['sample_id']} — {r['assignment_status']} ({r['confidence_level']})")
        lines.append("")
        lines.append(f"- family: `{r['family_id']}`, composition: `{r['composition_label']}` "
                     f"(x = {r['composition_x']}), cycle {r['primary_cycle']}")
        if r.get("E_pa_V") is not None:
            sel = r.get("selected_candidate") or {}
            lines.append(f"- E_pa = {r['E_pa_V']:.4f} V, E_pc = {r['E_pc_V']:.4f} V, "
                         f"ΔEp = {r['delta_Ep_V'] * 1000:.1f} mV, "
                         f"midpoint = {r['candidate_midpoint_V']:.4f} V")
            lines.append(f"- E_half (calibration output) = "
                         f"{r['E_half_V'] if r['E_half_V'] is not None else 'null'}, "
                         f"calibration_eligible = {r['calibration_eligible']}")
            feats = ", ".join(f"{k}={v:.2f}" if v is not None else f"{k}=missing"
                              for k, v in sel.get("feature_scores", {}).items())
            lines.append(f"- evidence: L_eff = {sel.get('effective_score')}, q = "
                         f"{sel.get('evidence_coverage')}, margin = {r.get('margin')} "
                         f"({r.get('margin_type')}); {feats}")
            if sel.get("missing_reasons"):
                lines.append("- missing features: " + "; ".join(
                    f"{k} ({v})" for k, v in sel["missing_reasons"].items()))
        elif r.get("single_peak_candidate"):
            s = r["single_peak_candidate"]
            lines.append(f"- single {s['branch']} peak at {s['E_V']:.4f} V, SNR {s['snr']}; "
                         "no formal half-wave potential")
        lines.append(f"- decision: {r['decision_reason']}")
        if r.get("qc_flags"):
            lines.append("- QC: " + "; ".join(f"`{f['code']}`({f['severity']})" for f in r["qc_flags"]))
        if r.get("alternatives"):
            lines.append("- competing candidates:")
            for a in r["alternatives"]:
                lines.append(f"    - {a['pair_id']}: {a['E_pa_V']:.4f}/{a['E_pc_V']:.4f} V, "
                             f"ΔEp {a['delta_Ep_V'] * 1000:.0f} mV, L_eff {a['effective_score']} — "
                             f"{a['why_not_selected']}")
        lines.append("")
    (outdir / "assignment_report.md").write_text("\n".join(lines), encoding="utf-8")

    an = ["# Anomaly report", "",
          "Samples that were not accepted, with the observed problem and a recommended action. "
          "Recommendations are suggestions for experimental follow-up, not conclusions.", ""]
    n = 0
    for r in records:
        if r["assignment_status"] == STATUS_ACCEPTED:
            continue
        n += 1
        blockers = ", ".join(f["code"] for f in r.get("qc_flags", []) if f["severity"] == "blocker")
        an.append(f"## {r['sample_id']} — {r['assignment_status']}")
        an.append("")
        an.append(f"- flags: " + (", ".join(f"`{f['code']}`" for f in r.get("qc_flags", [])) or "none"))
        if blockers:
            an.append(f"- blocking: {blockers}")
        an.append(f"- reason: {r['decision_reason']}")
        an.append(f"- suggested action: {_suggest(r)}")
        an.append("")
    if n == 0:
        an.append("No anomalies: every sample was accepted under the current configuration.")
    (outdir / "anomaly_report.md").write_text("\n".join(an), encoding="utf-8")

    fam_lines = ["# Cross-composition global paths", ""]
    for f in families:
        fam_lines.append(f"## family {f['family_id']}")
        fam_lines.append("")
        fam_lines.append(f"- tracked: {f['tracked']}, objective J = {f['objective']}")
        if f.get("notes"):
            fam_lines.append("- notes: " + "; ".join(f["notes"] if isinstance(f["notes"], list) else []))
        fam_lines.append("- selection: " + ", ".join(f"{k}→{v}" for k, v in f["global_selection"].items())
                         if f.get("global_selection") else "- selection: (not tracked)")
        if f.get("stability"):
            fam_lines.append("- lambda sensitivity recorded in `global_paths.json`")
        fam_lines.append("")
    (outdir / "global_paths.md").write_text("\n".join(fam_lines), encoding="utf-8")
    return {"assignment_report": str(outdir / "assignment_report.md"),
            "anomaly_report": str(outdir / "anomaly_report.md"),
            "global_paths_md": str(outdir / "global_paths.md")}


def _suggest(r) -> str:
    codes = {f["code"] for f in r.get("qc_flags", [])}
    tips = []
    if "NO_RELIABLE_PAIR" in codes or r["assignment_status"] == STATUS_REJECTED:
        tips.append("re-measure with a blank (no-Fc) sample of the same composition and a wider window")
    if "BACKGROUND_DOMINATED" in codes or "BASELINE_SENSITIVE" in codes:
        tips.append("acquire a blank CV and, if possible, a full-cycle background at the same scan rate")
    if "LARGE_PEAK_SEPARATION" in codes:
        tips.append("measure Ru by EIS and check for uncompensated resistance / slow kinetics")
    if "AMBIGUOUS_ASSIGNMENT" in codes:
        tips.append("run an Fc concentration series to identify which peak scales with Fc")
    if "NOISE_ESTIMATE_UNRELIABLE" in codes:
        tips.append("supply raw instrument data (not a digitised figure) or an instrument noise floor")
    if "PDF_DIGITIZED" in codes:
        tips.append("replace digitised data with the original instrument export")
    if "IR_UNCORRECTED" in codes:
        tips.append("record uncompensated resistance and the already-compensated fraction")
    if "EDGE_TRUNCATED" in codes:
        tips.append("extend the potential window so the peak and its baselines are fully inside")
    if "COMPOSITION_OUTLIER" in codes:
        tips.append("repeat this composition; the deviation may be real or a preparation error")
    if not tips:
        tips.append("manual review of the candidate table and diagnostic figure")
    return "; ".join(dict.fromkeys(tips))


def records_for_output(records: list[dict], locals_by_id: dict) -> list[dict]:
    """Attach the full pair table (including non-conventional rows and pruning)."""
    out = []
    for r in records:
        local = locals_by_id.get(r["sample_id"])
        rr = dict(r)
        pairs = []
        if local is not None:
            pairs = [p.to_dict() for p in local.pairs] + [p.to_dict() for p in local.nonconventional_pairs]
        rr["_pairs_all"] = pairs
        out.append(rr)
    return out
