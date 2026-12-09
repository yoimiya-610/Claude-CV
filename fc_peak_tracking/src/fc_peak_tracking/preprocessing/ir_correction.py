"""Optional uncompensated-resistance correction (spec 4.1).

E_corr(t) = E_obs(t) - I(t) * R_u,eff, with R_u,eff = R_u * (1 - compensated fraction).
The correction always uses the total current; nothing here "deducts" a fixed
amount from the peak separation.
"""
from __future__ import annotations

import numpy as np


def resolve_resistance(meta) -> tuple[float | None, str, list[str]]:
    notes: list[str] = []
    ru = meta.uncompensated_resistance_ohm
    if ru is None:
        return None, "missing", ["no uncompensated resistance in metadata"]
    try:
        ru = float(ru)
    except (TypeError, ValueError):
        return None, "invalid", [f"uncompensated resistance is not numeric: {ru!r}"]
    if not np.isfinite(ru) or ru <= 0:
        return None, "invalid", [f"uncompensated resistance must be positive, got {ru!r}"]
    comp = meta.ru_compensated_fraction
    if comp is None:
        notes.append("compensated fraction unknown: full Ru applied (may double-compensate)")
        comp = 0.0
    comp = float(comp)
    if not (0.0 <= comp < 1.0):
        return None, "invalid", [f"compensated fraction must be in [0,1), got {comp!r}"]
    r_eff = ru * (1.0 - comp)
    notes.append(f"R_u={ru:g} ohm, compensated fraction {comp:g}, effective {r_eff:g} ohm")
    if meta.ru_source:
        notes.append(f"R_u source: {meta.ru_source}")
    else:
        notes.append("R_u source not recorded")
    return r_eff, "applied", notes


def apply_ir_correction(trace, cfg) -> tuple[np.ndarray, bool, str | None]:
    mode = cfg.get("preprocessing.ir_correction")
    if mode == "none":
        return trace.potential_V.copy(), False, "iR correction disabled by configuration"
    r_eff, status, notes = resolve_resistance(trace.meta)
    if status != "applied" or r_eff is None:
        return trace.potential_V.copy(), False, "; ".join(notes)
    E_corr = trace.potential_V - trace.current_A * r_eff
    # a correction that makes the sweep non-monotonic at the turn is not usable
    return E_corr, True, "; ".join(notes)
