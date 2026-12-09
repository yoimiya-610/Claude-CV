"""Synthetic demonstration dataset + full run.

The dataset mirrors the scenario classes of the specification (clean series,
double oxidation, large separation, background-dominated, single peak,
non-monotonic trend, a missing middle composition).  It exercises the code
paths; it is **not** an accuracy statement about real data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import Config
from .simulation import RedoxSystem
from .synthetic import SynthSpec, build_trace


def scenarios() -> list[tuple[SynthSpec, dict]]:
    """The demonstration scenario table (also used by tools/validate_synthetic.py)."""
    out = []
    # 1) clean linear series, 4 compositions
    for i, x in enumerate([0.0, 0.25, 0.5, 0.75]):
        out.append((SynthSpec(sample_id=f"L{i + 1:02d}", family_id="DEMO-LINEAR", composition_x=x,
                              composition_label=f"{i}:{4 - i}", E0_V=3.10 + 0.10 * x, seed=10 + i),
                    {"expect": "accepted", "scenario": "clean linear series"}))
    # 2) double oxidation: strong extra oxidation 200 mV away, no partner
    for i, x in enumerate([0.0, 0.25]):
        extra = RedoxSystem(E0_V=3.22, C_bulk_mol_cm3=6.0e-7, k0_cm_s=5.0e-5)
        out.append((SynthSpec(sample_id=f"D{i + 1:02d}", family_id="DEMO-DOUBLE", composition_x=x,
                              composition_label=f"x={x:g}", E0_V=3.24 + 0.05 * x, seed=20 + i,
                              extra_systems=[extra]),
                    {"expect": "accepted/review", "scenario": "double oxidation peak"}))
    # 3) large peak separation from slow kinetics
    for i, x in enumerate([0.0, 0.25]):
        out.append((SynthSpec(sample_id=f"S{i + 1:02d}", family_id="DEMO-SLOW", composition_x=x,
                              composition_label=f"x={x:g}", E0_V=3.20, k0_cm_s=2.0e-4, seed=30 + i),
                    {"expect": "review", "scenario": "quasi-reversible, large separation"}))
    # 4) background dominated: steep linear background + heavy noise
    for i, x in enumerate([0.0, 0.25]):
        out.append((SynthSpec(sample_id=f"B{i + 1:02d}", family_id="DEMO-BACKGROUND", composition_x=x,
                              composition_label=f"x={x:g}", E0_V=3.05, concentration_mol_cm3=4e-7,
                              bg_slope_A_per_V=2.0e-5, noise_A=4e-8, seed=40 + i),
                    {"expect": "review/rejected", "scenario": "background dominated"}))
    # 5) irreversible single oxidation peak (no reduction partner)
    out.append((SynthSpec(sample_id="P01", family_id="DEMO-SINGLE", composition_x=None,
                          composition_label="single", E0_V=3.30, k0_cm_s=3.0e-6, seed=50),
                {"expect": "single_peak/rejected", "scenario": "oxidation without partner"}))
    # 6) non-monotonic trend
    trend = {0.0: 3.12, 0.25: 3.30, 0.5: 3.16, 0.75: 3.34}
    for i, x in enumerate([0.0, 0.25, 0.5, 0.75]):
        out.append((SynthSpec(sample_id=f"N{i + 1:02d}", family_id="DEMO-NONMONO", composition_x=x,
                              composition_label=f"x={x:g}", E0_V=trend[x], seed=60 + i),
                    {"expect": "accepted", "scenario": "non-monotonic composition trend"}))
    # 7) family with a missing middle composition (no Fc added)
    for i, x in enumerate([0.0, 0.5, 1.0]):
        if x == 0.5:
            out.append((SynthSpec(sample_id=f"M{i + 1:02d}", family_id="DEMO-MISSING", composition_x=x,
                                  composition_label=f"x={x:g}", concentration_mol_cm3=0.0,
                                  bg_slope_A_per_V=2.0e-7, noise_A=1.2e-8, seed=70 + i),
                        {"expect": "rejected", "scenario": "no Fc in the middle composition"}))
        else:
            out.append((SynthSpec(sample_id=f"M{i + 1:02d}", family_id="DEMO-MISSING", composition_x=x,
                                  composition_label=f"x={x:g}", E0_V=3.14 + 0.08 * x, seed=70 + i),
                        {"expect": "accepted", "scenario": "missing middle composition"}))
    return out


def build_demo(outdir: str | Path, cfg: Config) -> int:
    out = Path(outdir)
    data_dir = out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"defaults": {"input_type": "csv", "columns": {"potential": "potential_V",
                                                              "current": "current_A",
                                                              "time": "time_s"},
                             "units": {"potential": "V", "current": "A"},
                             "current_sign": "anodic_positive",
                             "reference_unit": "internal_test_reference"},
                "samples": []}
    truth_rows = []
    for spec, note in scenarios():
        trace, truth = build_trace(spec)
        table = pd.DataFrame({
            "time_s": np.arange(trace.current_A.size) * 0.2,
            "potential_V": trace.potential_V,
            "current_A": trace.current_A,
        })
        fname = f"{spec.sample_id}.csv"
        table.to_csv(data_dir / fname, index=False, float_format="%.12g")
        manifest["samples"].append({
            "sample_id": spec.sample_id, "family_id": spec.family_id, "file": str(Path("data") / fname),
            "composition_label": spec.composition_label, "composition_x": spec.composition_x,
            "composition_basis": "molar" if spec.composition_x is not None else None,
            "scan_rate_V_s": spec.scan_rate_V_s, "temperature_K": spec.temperature_K,
            "reference_id": spec.reference_id, "source_type": "synthetic",
            "uncompensated_resistance_ohm": spec.Ru_ohm or None,
            "ru_compensated_fraction": 0.0 if spec.Ru_ohm else None,
            "ru_source": "synthetic" if spec.Ru_ohm else None,
        })
        truth_rows.append({
            "sample_id": spec.sample_id, "family_id": spec.family_id,
            "composition_x": spec.composition_x, "E0_V": spec.E0_V,
            "E_pa_true_V": truth["E_pa_V"], "E_pc_true_V": truth["E_pc_V"],
            "E_half_true_V": (None if truth["E_pa_V"] is None or truth["E_pc_V"] is None
                              else 0.5 * (truth["E_pa_V"] + truth["E_pc_V"])),
            "scenario": note["scenario"], "expected": note["expect"],
        })
    man_path = out / "manifest.yaml"
    man_path.write_text(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True), encoding="utf-8")
    pd.DataFrame(truth_rows).to_csv(out / "truth.csv", index=False)

    from .batch import run_batch
    res = run_batch(man_path, cfg, out / "results")
    print(f"demo: {res['n_samples']} synthetic samples -> " +
          ", ".join(f"{k}={v}" for k, v in sorted(res["status_counts"].items())))
    print(f"manifest: {man_path}")
    print(f"results:  {res['outdir']}")
    return 0
