"""Synthetic validation run with performance metrics (spec 14.4).

Usage:
    PYTHONPATH=src python3 tools/validate_synthetic.py --out validation_output

The metrics quantify how the *implementation* behaves on simulated CVs with
known peak positions.  They say nothing about accuracy on real electrolytes:
the parameters remain initial heuristics until the blank / concentration /
scan-rate / EIS experiments of spec 14.1 are done.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from fc_peak_tracking.assignment.confidence import finalize_assignment
from fc_peak_tracking.config import load_config
from fc_peak_tracking.demo import scenarios
from fc_peak_tracking.models import (STATUS_ACCEPTED, STATUS_ERROR, STATUS_REJECTED, STATUS_REVIEW,
                                     STATUS_SINGLE)
from fc_peak_tracking.synthetic import build_trace
from fc_peak_tracking.workflow import analyze_cv, family_groups, track_family

TOL_V = 0.015


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="validation_output")
    ap.add_argument("--tolerance-mV", type=float, default=15.0)
    args = ap.parse_args(argv)
    tol = args.tolerance_mV / 1000.0

    cfg = load_config()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    specs = scenarios()
    t0 = time.time()
    locals_, truths, notes, traces = [], {}, {}, {}
    for spec, note in specs:
        trace, truth = build_trace(spec)
        traces[spec.sample_id] = trace
        truths[spec.sample_id] = truth
        notes[spec.sample_id] = note
        locals_.append(analyze_cv(trace, cfg))
    analysis_time = time.time() - t0

    families = []
    fam_of = {}
    for fam_id, group in family_groups(locals_).items():
        fr = track_family(group, None, cfg)
        families.append(fr)
        for r in group:
            fam_of[r.meta.sample_id] = fr

    records = {r.meta.sample_id: finalize_assignment(r, fam_of.get(r.meta.sample_id), cfg)
               for r in locals_}

    rows = []
    for sid, rec in records.items():
        truth = truths[sid]
        tp, tc = truth["E_pa_V"], truth["E_pc_V"]
        has_truth = tp is not None and tc is not None
        cands = rec.get("candidates", [])
        ox_ok = any(c["branch"] == "anodic" and abs(c["E_peak_V"] - tp) <= tol for c in cands) if tp else False
        red_ok = any(c["branch"] == "cathodic" and abs(c["E_peak_V"] - tc) <= tol for c in cands) if tc else False
        pair_ok = (rec["E_pa_V"] is not None and tp is not None and abs(rec["E_pa_V"] - tp) <= tol
                   and tc is not None and abs(rec["E_pc_V"] - tc) <= tol)
        rows.append({
            "sample_id": sid, "family_id": rec["family_id"], "scenario": notes[sid]["scenario"],
            "status": rec["assignment_status"], "confidence": rec["confidence_level"],
            "E_pa_V": rec["E_pa_V"], "E_pc_V": rec["E_pc_V"], "E_half_V": rec["E_half_V"],
            "E_pa_true": tp, "E_pc_true": tc,
            "E_half_true": truth.get("E_half_V") if "E_half_V" in truth else (
                None if not has_truth else 0.5 * (tp + tc)),
            "candidate_ox_ok": ox_ok, "candidate_red_ok": red_ok, "pair_ok": pair_ok,
            "flags": ";".join(f["code"] for f in rec["qc_flags"]),
            "reason": rec["decision_reason"],
        })

    n = len(rows)
    with_pair = [r for r in rows if r["pair_ok"] or (r["E_pa_V"] is not None)]
    accepted = [r for r in rows if r["status"] == STATUS_ACCEPTED]
    recognizable = [r for r in rows if r["E_pa_true"] is not None and r["E_pc_true"] is not None]
    unassignable = [r for r in rows if r["E_pa_true"] is None or r["E_pc_true"] is None]

    metrics = {
        "tolerance_mV": args.tolerance_mV,
        "n_samples": n,
        "analysis_seconds": round(analysis_time, 2),
        "candidate_recall_ox": _ratio([r["candidate_ox_ok"] for r in recognizable]),
        "candidate_recall_red": _ratio([r["candidate_red_ok"] for r in recognizable]),
        "pair_assignment_accuracy": _ratio([r["pair_ok"] for r in recognizable]),
        "acceptance_coverage": _ratio([r["status"] == STATUS_ACCEPTED for r in recognizable]),
        "accepted_precision": _ratio([r["pair_ok"] for r in accepted]) if accepted else None,
        "false_acceptance_rate": _ratio([r["status"] == STATUS_ACCEPTED for r in unassignable])
        if unassignable else None,
        "abstention_recall_on_unassignable": _ratio(
            [r["status"] != STATUS_ACCEPTED for r in unassignable]) if unassignable else None,
        "status_counts": _counts([r["status"] for r in rows]),
        "mae_mV": {
            "E_pa": _mae([(r["E_pa_V"], r["E_pa_true"]) for r in with_pair if r["E_pa_V"] is not None]),
            "E_pc": _mae([(r["E_pc_V"], r["E_pc_true"]) for r in with_pair if r["E_pc_V"] is not None]),
            "E_half": _mae([(r["E_half_V"], r["E_half_true"]) for r in rows if r["E_half_V"] is not None]),
        },
        "n_used_for_mae": {
            "E_pa": sum(1 for r in rows if r["E_pa_V"] is not None and r["E_pa_true"] is not None),
            "E_pc": sum(1 for r in rows if r["E_pc_V"] is not None and r["E_pc_true"] is not None),
            "E_half": sum(1 for r in rows if r["E_half_V"] is not None),
        },
        "samples": rows,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out / "validation_report.md").write_text(_report(metrics, cfg), encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k != "samples"}, indent=2))
    print(f"wrote {out / 'metrics.json'} and {out / 'validation_report.md'}")
    return 0


def _ratio(flags):
    vals = [bool(f) for f in flags]
    return round(sum(vals) / len(vals), 4) if vals else None


def _counts(items):
    out = {}
    for i in items:
        out[i] = out.get(i, 0) + 1
    return out


def _mae(pairs):
    vals = [(a, b) for a, b in pairs if a is not None and b is not None]
    if not vals:
        return None
    return round(float(np.mean([abs(a - b) for a, b in vals])) * 1000, 2)


def _report(m: dict, cfg) -> str:
    lines = ["# Synthetic validation report", "",
             "**Scope.** These metrics were obtained on simulated CVs whose peak positions are known "
             "exactly. They measure whether the implementation behaves as designed; they are **not** "
             "evidence of accuracy on real electrolytes, and none of the configuration parameters is "
             "thereby validated. See spec 14.1 for the experiments required to obtain ground truth.", "",
             f"Configuration hash: `{cfg.hash[:16]}`, parameter status: "
             f"`{cfg.get('parameter_status.default')}` (validated list: "
             f"{cfg.get('parameter_status.validated') or 'empty'}).", "",
             "## Summary", "",
             f"- samples: {m['n_samples']}, analysis time {m['analysis_seconds']} s "
             f"({m['analysis_seconds'] / max(m['n_samples'], 1):.2f} s/sample)",
             f"- status counts: " + ", ".join(f"{k} {v}" for k, v in sorted(m["status_counts"].items())),
             f"- candidate recall (oxidation / reduction): {m['candidate_recall_ox']} / "
             f"{m['candidate_recall_red']} (within {m['tolerance_mV']} mV)",
             f"- pair assignment accuracy: {m['pair_assignment_accuracy']}",
             f"- acceptance coverage: {m['acceptance_coverage']}",
             f"- accepted precision: {m['accepted_precision']}",
             f"- false acceptance rate on unassignable samples: {m['false_acceptance_rate']}",
             f"- abstention recall on unassignable samples (not accepted): "
             f"{m['abstention_recall_on_unassignable']}",
             "- MAE (mV): " + ", ".join(f"{k} {v}" for k, v in m["mae_mv"].items())
             if "mae_mv" in m else "- MAE (mV): " + ", ".join(f"{k} {v}" for k, v in m["mae_mV"].items()),
             "- MAE sample counts: " + ", ".join(f"{k} {v}" for k, v in m["n_used_for_mae"].items()),
             "", "## Per-sample results", "",
             "| sample | scenario | status | confidence | E_pa (V) | E_pa true | Δ | flags |",
             "|---|---|---|---|---:|---:|---:|---|"]
    for r in m["samples"]:
        d = "-" if r["E_pa_V"] is None or r["E_pa_true"] is None else f"{1000 * (r['E_pa_V'] - r['E_pa_true']):+.1f}"
        lines.append(f"| {r['sample_id']} | {r['scenario']} | {r['status']} | {r['confidence']} | "
                     f"{_fmt(r['E_pa_V'])} | {_fmt(r['E_pa_true'])} | {d} | {r['flags']} |")
    lines += ["", "## Interpretation limits", "",
              "- Peak-shape scores are high because the template and the synthetic data come from the same "
              "physical model; on real data this term will be lower and must be validated separately.",
              "- Scenarios with a displaced, non-Fc oxidation peak also exercise cross-composition "
              "continuity, but this is a soft constraint: it never overrides single-curve evidence.",
              "- The demonstration dataset contains no replicate CVs, no blank-difference case and no "
              "EIS-based Ru, so baseline, noise and iR behaviour are only exercised qualitatively.", ""]
    return "\n".join(lines)


def _fmt(v):
    return "-" if v is None else f"{v:.4f}"


if __name__ == "__main__":
    sys.exit(main())
