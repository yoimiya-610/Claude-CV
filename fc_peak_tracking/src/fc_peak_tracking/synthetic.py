"""Synthetic CV datasets with known ground truth.

These tools support unit/integration tests and the validation report.  They are
**not** experimental evidence: agreement with simulated data validates the
implementation, not the chemistry, and cannot substitute for the blank,
concentration-series, scan-rate and EIS experiments required by spec 14.1.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .models import CVTrace, SampleMeta
from .simulation import RedoxSystem, simulate_cv


@dataclass
class SynthSpec:
    sample_id: str
    family_id: str = "SYN"
    composition_x: float | None = None
    composition_label: str | None = None
    E0_V: float = 3.15
    k0_cm_s: float = 10.0
    concentration_mol_cm3: float = 1.0e-6
    scan_rate_V_s: float = 0.005
    E_low_V: float = 2.75
    E_high_V: float = 3.55
    n_per_half: int = 851
    temperature_K: float = 298.15
    area_cm2: float = 0.07
    noise_A: float = 5.0e-9
    bg_slope_A_per_V: float = 2.0e-7
    capacitive_A: float = 3.0e-7
    Ru_ohm: float = 0.0
    extra_systems: list = field(default_factory=list)   # [(RedoxSystem, ) ...]
    reference_id: str | None = "internal_test_reference"
    seed: int = 0
    current_units: str = "A"
    n_cycles: int = 1
    observed_ru_applied: bool = True


def build_trace(spec: SynthSpec) -> tuple[CVTrace, dict]:
    """Return (trace, truth) where truth records the simulated peak positions."""
    rng = np.random.default_rng(spec.seed)
    prog = []
    for _ in range(spec.n_cycles):
        up = np.linspace(spec.E_low_V, spec.E_high_V, spec.n_per_half)
        down = np.linspace(spec.E_high_V, spec.E_low_V, spec.n_per_half)
        prog.append(np.concatenate([up, down]))
    E = np.concatenate(prog)
    system = RedoxSystem(E0_V=spec.E0_V, C_bulk_mol_cm3=spec.concentration_mol_cm3,
                         k0_cm_s=spec.k0_cm_s, n=1)
    sim = simulate_cv(E, system, scan_rate_V_s=spec.scan_rate_V_s, area_cm2=spec.area_cm2,
                      temperature_K=spec.temperature_K, Ru_ohm=spec.Ru_ohm)
    I = sim.I_A.copy()
    for extra in spec.extra_systems:
        s2 = simulate_cv(E, extra, scan_rate_V_s=spec.scan_rate_V_s, area_cm2=spec.area_cm2,
                         temperature_K=spec.temperature_K, Ru_ohm=spec.Ru_ohm)
        I += s2.I_A
    dE = np.diff(E, prepend=E[0])
    sweep = np.sign(np.where(dE == 0, 1.0, dE))
    I = I + spec.capacitive_A * sweep + spec.bg_slope_A_per_V * (E - spec.E_low_V)
    if spec.noise_A > 0:
        I = I + rng.normal(0.0, spec.noise_A, E.size)
    I_out = I
    if spec.current_units == "uA":
        I_out = I * 1e6
    meta = SampleMeta(
        sample_id=spec.sample_id, family_id=spec.family_id,
        composition_label=spec.composition_label, composition_x=spec.composition_x,
        composition_basis="molar" if spec.composition_x is not None else None,
        scan_rate_V_s=spec.scan_rate_V_s, temperature_K=spec.temperature_K,
        reference_id=spec.reference_id, source_type="synthetic",
        uncompensated_resistance_ohm=spec.Ru_ohm if spec.Ru_ohm > 0 else None,
        ru_compensated_fraction=0.0 if spec.Ru_ohm > 0 else None,
        ru_source="synthetic" if spec.Ru_ohm > 0 else None,
        electrode_area_cm2=spec.area_cm2,
    )
    truth = {
        "E0_V": spec.E0_V,
        "E_pa_V": None, "E_pc_V": None,
        "current_unit_reported": spec.current_units,
        "simulation_notes": list(sim.notes),
    }
    v = int(np.argmax(E))
    up, down = slice(0, v + 1), slice(v, E.size)
    from .numerics import find_peaks
    pu = find_peaks(sim.I_A[up], prominence=0.25 * np.ptp(sim.I_A[up]))["peaks"]
    pd = find_peaks(-sim.I_A[down], prominence=0.25 * np.ptp(sim.I_A[down]))["peaks"]
    if spec.concentration_mol_cm3 <= 0:
        # no redox species: there is no peak to report, whatever the detector finds
        pu = np.zeros(0, dtype=int)
        pd = np.zeros(0, dtype=int)
    if pu.size and pd.size:
        truth["E_pa_V"] = float(E[up][pu[np.argmax(sim.I_A[up][pu])]])
        truth["E_pc_V"] = float(E[v + pd[np.argmin(sim.I_A[down][pd])]])
    return CVTrace(meta=meta, potential_V=E, current_A=I_out), truth


def family(base: SynthSpec, xs: list[float], **overrides) -> list[tuple[CVTrace, dict]]:
    """Build a composition series; ``E0`` can be a callable of x via overrides."""
    out = []
    for i, x in enumerate(xs):
        params = dict(base.__dict__)
        params.update(overrides)
        e0 = params.pop("E0_of_x", None)
        sid = params.pop("sample_id_prefix", base.family_id)
        if callable(e0):
            params["E0_V"] = float(e0(x))
        params["composition_x"] = x
        params["composition_label"] = params.get("composition_label") or f"x={x:g}"
        params["sample_id"] = f"{sid}-{i:02d}"
        params["seed"] = base.seed + i
        out.append(build_trace(SynthSpec(**params)))
    return out
