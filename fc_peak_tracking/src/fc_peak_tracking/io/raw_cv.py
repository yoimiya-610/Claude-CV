"""Instrument raw-data adapter (CSV / TSV).

Units and current sign must be stated explicitly; they are never inferred from
magnitude (spec 2.1).  The trace keeps original sampling order.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..models import CVTrace, SampleMeta

POTENTIAL_SCALE = {"V": 1.0, "mV": 1.0e-3}
UNIT_SCALE = {"A": 1.0, "mA": 1.0e-3, "uA": 1.0e-6, "µA": 1.0e-6, "nA": 1.0e-9, "pA": 1.0e-12}


class InputError(ValueError):
    """Raised when an input file or manifest entry cannot be interpreted."""


def load_manifest(path: str | Path) -> dict:
    p = Path(path)
    with open(p, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict) or "samples" not in data:
        raise InputError("manifest must be a mapping with a 'samples' list")
    if not isinstance(data["samples"], list) or not data["samples"]:
        raise InputError("manifest 'samples' must be a non-empty list")
    data.setdefault("defaults", {})
    return data


def _get(spec: dict, defaults: dict, key: str, default=None):
    return spec.get(key, defaults.get(key, default))


def _resolve(path: str, base: Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (base / p)


def load_raw_cv(spec: dict, defaults: dict, base_dir: str | Path) -> CVTrace:
    base = Path(base_dir)
    fname = _get(spec, defaults, "file")
    if not fname:
        raise InputError(f"sample {spec.get('sample_id')!r}: no 'file' given")
    path = _resolve(str(fname), base)
    if not path.exists():
        raise InputError(f"input file not found: {path}")
    cols = _get(spec, defaults, "columns", {}) or {}
    pot_col = cols.get("potential", "potential_V")
    cur_col = cols.get("current", "current_A")
    time_col = cols.get("time")
    cycle_col = cols.get("cycle")
    units = _get(spec, defaults, "units", {}) or {}
    pot_unit = units.get("potential", _get(spec, defaults, "potential_unit", "V"))
    cur_unit = units.get("current", _get(spec, defaults, "current_unit", "A"))
    if pot_unit not in POTENTIAL_SCALE:
        raise InputError(f"unsupported potential unit {pot_unit!r}")
    if cur_unit not in UNIT_SCALE:
        raise InputError(f"unsupported current unit {cur_unit!r}")
    sign = _get(spec, defaults, "current_sign", "anodic_positive")
    if sign not in ("anodic_positive", "cathodic_positive"):
        raise InputError(f"unsupported current_sign {sign!r}")

    sep = _get(spec, defaults, "delimiter")
    if sep is None:
        sep = "\t" if path.suffix.lower() in (".tsv", ".tab") else ","
    try:
        df = pd.read_csv(path, sep=sep, comment=_get(spec, defaults, "comment", "#"))
    except Exception as exc:  # noqa: BLE001 - surface the real parser error
        raise InputError(f"could not read {path}: {exc}") from exc
    missing = [c for c in (pot_col, cur_col) if c not in df.columns]
    if missing:
        raise InputError(f"{path.name}: missing column(s) {missing}; available: {list(df.columns)}")
    E = pd.to_numeric(df[pot_col], errors="coerce").to_numpy(float) * POTENTIAL_SCALE[pot_unit]
    I = pd.to_numeric(df[cur_col], errors="coerce").to_numpy(float) * UNIT_SCALE[cur_unit]
    if sign == "cathodic_positive":
        I = -I
    t = None
    if time_col and time_col in df.columns:
        t = pd.to_numeric(df[time_col], errors="coerce").to_numpy(float)
    cyc = None
    if cycle_col and cycle_col in df.columns:
        cyc = df[cycle_col].to_numpy()
    if not np.all(np.isfinite(E)) or not np.all(np.isfinite(I)):
        n_bad = int(np.sum(~np.isfinite(E) | ~np.isfinite(I)))
        raise InputError(f"{path.name}: {n_bad} non-numeric row(s) in potential/current columns")

    meta = SampleMeta(
        sample_id=str(spec.get("sample_id") or path.stem),
        family_id=spec.get("family_id"),
        composition_label=spec.get("composition_label"),
        composition_x=spec.get("composition_x"),
        composition_basis=spec.get("composition_basis"),
        composition=spec.get("composition") or {},
        scan_rate_V_s=spec.get("scan_rate_V_s"),
        temperature_K=spec.get("temperature_K"),
        reference_id=spec.get("reference_id", _get(spec, defaults, "reference_id")),
        fc_concentration_mol_L=spec.get("fc_concentration_mol_L"),
        uncompensated_resistance_ohm=spec.get("uncompensated_resistance_ohm"),
        ru_compensated_fraction=spec.get("ru_compensated_fraction"),
        ru_source=spec.get("ru_source"),
        electrode_area_cm2=spec.get("electrode_area_cm2"),
        blank_sample_id=spec.get("blank_sample_id"),
        source_type=spec.get("source_type", "instrument_raw"),
        source_file=str(path),
        current_unit_known=True,
        extra={k: v for k, v in spec.items()
               if k not in {"sample_id", "family_id", "file", "columns", "units"}},
    )
    log = [f"loaded {path.name}: {len(E)} samples, potential in {pot_unit}, current in {cur_unit}, "
           f"sign={sign}"]
    if spec.get("temperature_K") is None:
        log.append("temperature not provided: figures using the default temperature are marked assumed")
    return CVTrace(meta=meta, potential_V=E, current_A=I, time_s=t, cycle_id=cyc, input_log=log)
