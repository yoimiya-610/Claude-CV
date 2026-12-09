"""Independent cross-checks of a real-data run.

Two references are used, neither of which is ground truth:

1. **Instrument peak picker.**  The CHI export lists ``Ep``/``ip`` for every
   scan segment.  That is a different algorithm (per-segment extremum) run by
   the instrument software on the same data, so agreement is an independent
   sanity check on peak *location*, not on assignment.
2. **Legacy summary table** (``00_Electrochemical_Parameters_Summary.csv``),
   i.e. the historical annotation the specification treats as a regression
   anchor.  It was produced by a human/AI reading of the same figures and is
   known to be partly wrong; disagreement is informative, not automatically an
   error in either direction.

Usage:
    python3 tools/validate_real.py --run ../real_data_output \
        --manifest manifests/20250827_all.yaml \
        --legacy ../20250827/Origin_Figures/00_Electrochemical_Parameters_Summary.csv \
        --out ../real_data_output/validation_report.md
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fc_peak_tracking.io.chi_text import read_chi_text  # noqa: E402

MATCH_TOL_V = 0.010


def _branch_peaks(path: Path) -> tuple[list[float], list[float]]:
    """Anodic / cathodic ``Ep`` values the instrument wrote into the export."""
    try:
        parsed = read_chi_text(path)
    except Exception:  # noqa: BLE001
        return [], []
    ox, red = [], []
    for p in parsed["peaks"]:
        ep, ip = p.get("ep_V"), p.get("ip_A")
        if ep is None or ip is None:
            continue
        (ox if ip > 0 else red).append(float(ep))
    return ox, red


def _nearest(value: float | None, pool: list[float]) -> float | None:
    if value is None or not pool:
        return None
    return min(abs(value - v) for v in pool)


def _summary(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return {"n": 0}
    vals = sorted(vals)
    return {
        "n": len(vals),
        "median_mV": round(1000 * st.median(vals), 2),
        "mean_mV": round(1000 * st.fmean(vals), 2),
        "p90_mV": round(1000 * vals[min(len(vals) - 1, int(round(0.9 * (len(vals) - 1))))], 2),
        "max_mV": round(1000 * vals[-1], 2),
        "within_5mV": sum(1 for v in vals if v <= 0.005),
        "within_10mV": sum(1 for v in vals if v <= 0.010),
    }


def build(run_dir: Path, manifest_path: Path, legacy_csv: Path | None, tol: float) -> dict:
    man = yaml.safe_load(open(manifest_path, encoding="utf-8"))
    root = manifest_path.parent / man.get("root", ".")
    by_id = {s["sample_id"]: s for s in man["samples"]}
    results = json.load(open(run_dir / "results.json", encoding="utf-8"))["samples"]

    per_sample = []
    for rec in results:
        sid = rec["sample_id"]
        spec = by_id.get(sid, {})
        path = (root / spec.get("file", "")).resolve() if spec.get("file") else None
        ox_inst, red_inst = _branch_peaks(path) if path else ([], [])
        d_ox = _nearest(rec.get("E_pa_V"), ox_inst)
        d_red = _nearest(rec.get("E_pc_V"), red_inst)
        per_sample.append({
            "sample_id": sid,
            "status": rec["assignment_status"],
            "confidence": rec["confidence_level"],
            "E_pa_V": rec.get("E_pa_V"),
            "E_pc_V": rec.get("E_pc_V"),
            "delta_Ep_mV": None if rec.get("delta_Ep_V") is None else round(1000 * rec["delta_Ep_V"], 1),
            "instrument_anodic_V": ox_inst,
            "instrument_cathodic_V": red_inst,
            "distance_oxidation_V": d_ox,
            "distance_reduction_V": d_red,
            "legacy_dEpa_mV": None,
            "legacy_dEpc_mV": None,
        })

    selected = [s for s in per_sample if s["E_pa_V"] is not None]
    instrument = {
        "n_with_selected_pair": len(selected),
        "oxidation": _summary([s["distance_oxidation_V"] for s in selected]),
        "reduction": _summary([s["distance_reduction_V"] for s in selected]),
        "tolerance_mV": tol * 1000,
    }

    legacy_rows = []
    if legacy_csv and Path(legacy_csv).exists():
        rows = list(csv.DictReader(open(legacy_csv, encoding="utf-8-sig")))
        for row in rows:
            ratio = (row.get("Ratio") or "").strip()
            rep = (row.get("Rep_5mVs_File") or "").strip()
            sysobj = (row.get("System") or "").strip()
            match = None
            for s in per_sample:
                spec = by_id.get(s["sample_id"], {})
                if Path(spec.get("file", "")).name != rep:
                    continue
                if ratio not in ("", "-") and spec.get("composition_label") != ratio:
                    continue
                if sysobj and not spec.get("condition_id", "").upper().startswith(
                        sysobj.replace("_", "-").upper()):
                    continue
                match = s
                break
            entry = {"system": sysobj, "ratio": ratio, "file": rep,
                     "legacy_E_pa": _float(row.get("Epa_V")), "legacy_E_pc": _float(row.get("Epc_V")),
                     "matched_sample": None, "dEpa_mV": None, "dEpc_mV": None}
            if match is not None:
                entry["matched_sample"] = match["sample_id"]
                entry["status"] = match["status"]
                if match["E_pa_V"] is not None and entry["legacy_E_pa"] is not None:
                    entry["dEpa_mV"] = round(1000 * (match["E_pa_V"] - entry["legacy_E_pa"]), 1)
                if match["E_pc_V"] is not None and entry["legacy_E_pc"] is not None:
                    entry["dEpc_mV"] = round(1000 * (match["E_pc_V"] - entry["legacy_E_pc"]), 1)
                match["legacy_dEpa_mV"] = entry["dEpa_mV"]
                match["legacy_dEpc_mV"] = entry["dEpc_mV"]
            legacy_rows.append(entry)
    matched = [r for r in legacy_rows if r["matched_sample"]]
    legacy = {
        "rows": len(legacy_rows),
        "matched": len(matched),
        "oxidation": _summary([None if r["dEpa_mV"] is None else abs(r["dEpa_mV"]) / 1000 for r in matched]),
        "reduction": _summary([None if r["dEpc_mV"] is None else abs(r["dEpc_mV"]) / 1000 for r in matched]),
        "abs_shift_over_20mV": [r for r in matched
                                if (r["dEpa_mV"] is not None and abs(r["dEpa_mV"]) > 20)
                                or (r["dEpc_mV"] is not None and abs(r["dEpc_mV"]) > 20)],
    } if legacy_rows else None

    status = {}
    for s in per_sample:
        key = (s["status"], s["confidence"])
        status[key] = status.get(key, 0) + 1
    return {
        "run": str(run_dir),
        "manifest": str(manifest_path),
        "n_samples": len(per_sample),
        "status_counts": {f"{k[0]}/{k[1]}": v for k, v in sorted(status.items())},
        "against_instrument_peak_picker": instrument,
        "against_legacy_table": legacy,
        "per_sample": per_sample,
        "legacy_rows": legacy_rows,
    }


def _float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def report(d: dict) -> str:
    inst = d["against_instrument_peak_picker"]
    L = ["# Real-data cross-check", "",
         "**What this is.** Two comparisons against references that are *not* ground truth. "
         "The instrument peak picker is a different algorithm applied to the same traces, so it "
         "checks peak *location*; the legacy table is the historical annotation the specification "
         "keeps as a regression anchor and is known to contain low-confidence and missing entries.", "",
         f"Run `{d['run']}`, manifest `{d['manifest']}`, {d['n_samples']} samples.",
         "", "## Status", ""]
    for k, v in d["status_counts"].items():
        L.append(f"- {k}: {v}")
    L += ["", "## Agreement with the instrument's own per-segment peak picker", "",
          f"Samples with a selected pair: {inst['n_with_selected_pair']}. Distance to the nearest "
          "instrument peak on the same branch:", "",
          "| branch | n | median | mean | p90 | max | within 5 mV | within 10 mV |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, label in (("oxidation", "oxidation"), ("reduction", "reduction")):
        s = inst[key]
        if not s.get("n"):
            L.append(f"| {label} | 0 | - | - | - | - | - | - |")
            continue
        L.append(f"| {label} | {s['n']} | {s['median_mV']} | {s['mean_mV']} | {s['p90_mV']} | "
                 f"{s['max_mV']} | {s['within_5mV']}/{s['n']} | {s['within_10mV']}/{s['n']} |")
    leg = d.get("against_legacy_table")
    if leg:
        L += ["", "## Agreement with the legacy summary table", "",
              f"{leg['matched']} of {leg['rows']} legacy rows matched to an analysed record "
              "(matched by representative file + ratio + system). Absolute difference:", "",
              "| branch | n | median | mean | p90 | max | within 10 mV |",
              "|---|---:|---:|---:|---:|---:|---:|"]
        for key, label in (("oxidation", "E_pa"), ("reduction", "E_pc")):
            s = leg[key]
            if not s.get("n"):
                L.append(f"| {label} | 0 | - | - | - | - | - |")
                continue
            L.append(f"| {label} | {s['n']} | {s['median_mV']} | {s['mean_mV']} | {s['p90_mV']} | "
                     f"{s['max_mV']} | {s['within_10mV']}/{s['n']} |")
        if leg["abs_shift_over_20mV"]:
            L += ["", "Rows differing by more than 20 mV (inspect these; the legacy value, the "
                  "chosen peak, or both may be wrong):", "",
                  "| system | ratio | file | legacy E_pa | ours E_pa | Δ | legacy E_pc | ours E_pc | Δ | status |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
            by_id = {s["sample_id"]: s for s in d["per_sample"]}
            for r in leg["abs_shift_over_20mV"]:
                s = by_id.get(r["matched_sample"], {})
                L.append(f"| {r['system']} | {r['ratio']} | `{r['file']}` | {_f(r['legacy_E_pa'])} | "
                         f"{_f(s.get('E_pa_V'))} | {_s(r['dEpa_mV'])} | {_f(r['legacy_E_pc'])} | "
                         f"{_f(s.get('E_pc_V'))} | {_s(r['dEpc_mV'])} | {r.get('status')} |")
    L += ["", "## Limits", "",
          "- The instrument picker takes the extremum of each whole segment: on a sloping background "
          "or with a shoulder it can report a different location than a background-corrected, "
          "smoothed peak, so a small median offset is expected in either direction.",
          "- Agreement on location says nothing about assignment: two peaks can both be found while "
          "the Fc one is chosen wrongly.",
          "- The legacy table's own confidence is mixed and 4 of its 29 rows are incomplete; it is a "
          "regression anchor, not truth.",
          "- Every parameter remains an initial heuristic (see `PARAMETER_STATUS.md`).", ""]
    return "\n".join(L)


def _f(v):
    return "-" if v is None else f"{v:.3f}"


def _s(v):
    return "-" if v is None else f"{v:+.0f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--legacy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--json")
    ap.add_argument("--tolerance-mV", type=float, default=10.0)
    args = ap.parse_args(argv)
    d = build(Path(args.run), Path(args.manifest),
              Path(args.legacy) if args.legacy else None, args.tolerance_mV / 1000.0)
    Path(args.out).write_text(report(d) + "\n", encoding="utf-8")
    if args.json:
        Path(args.json).write_text(json.dumps(d, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in d.items() if k != "per_sample"}, indent=2)[:2000])
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
