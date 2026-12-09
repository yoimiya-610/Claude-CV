"""CHI760E text-export adapter (``.txt`` written next to the ``.bin``).

The instrument export is a header block, an optional ``Results`` block with the
instrument's own single-peak picker, and a two-column table.  Only the table is
data; the header supplies the acquisition settings and the ``Results`` block is
kept as *auxiliary evidence* (``meta.extra['instrument_peaks']``) and is never
fed to the algorithm.  It is the instrument's own algorithm, not ground truth.

Units come from the column header (``Potential/V, Current/A``) and are never
inferred from magnitude.  The table is kept in file order: the scan segments are
segmented downstream from the potential turning points.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..models import CVTrace, SampleMeta
from .raw_cv import InputError

_TABLE_RE = re.compile(
    r"^\s*Potential\s*/\s*(?P<pot>[A-Za-zµμ]+)\s*,\s*Current\s*/\s*(?P<cur>[A-Za-zµμ]+)\s*$")
_KV_RE = re.compile(r"^\s*(?P<key>[A-Za-z][^=]{0,48}?)\s*=\s*(?P<value>.*?)\s*$")
_SEG_RE = re.compile(r"^\s*Segment\s+(?P<seg>\d+)\s*:\s*$")
_EP_RE = re.compile(r"^\s*Ep\s*=\s*(?P<v>[-+0-9.eE]+)\s*V\s*$")
_IP_RE = re.compile(r"^\s*ip\s*=\s*(?P<v>[-+0-9.eE]+)\s*A\s*$")
_AH_RE = re.compile(r"^\s*Ah\s*=\s*(?P<v>[-+0-9.eE]+)\s*C\s*$")

_POT_SCALE = {"V": 1.0, "mV": 1.0e-3}
_CUR_SCALE = {"A": 1.0, "mA": 1.0e-3, "uA": 1.0e-6, "µA": 1.0e-6, "nA": 1.0e-9, "pA": 1.0e-12}

# header keys we understand -> key in the returned dict
_HEADER_KEYS = {
    "Init E (V)": "init_E_V",
    "High E (V)": "high_E_V",
    "Low E (V)": "low_E_V",
    "Final E (V)": "final_E_V",
    "Init P/N": "init_polarity",
    "Scan Rate (V/s)": "scan_rate_V_s",
    "Segment": "segments",
    "Sample Interval (V)": "sample_interval_V",
    "Quiet Time (sec)": "quiet_time_s",
    "Sensitivity (A/V)": "sensitivity_A_per_V",
}


def looks_like_chi(path: str | Path) -> bool:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            head = [next(fh, "") for _ in range(4)]
    except OSError:
        return False
    return len(head) > 1 and head[1].strip() in (
        "Cyclic Voltammetry", "Open Circuit Potential - Time", "Linear Sweep Voltammetry")


def read_chi_text(path: str | Path) -> dict:
    """Parse a CHI text export into header dict, data table and instrument peaks."""
    p = Path(path)
    if not p.exists():
        raise InputError(f"input file not found: {p}")
    text = p.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    header: dict = {}
    peaks: list[dict] = []
    table_start = None
    pot_unit = cur_unit = None
    for i, line in enumerate(lines):
        if table_start is None:
            m = _TABLE_RE.match(line)
            if m:
                table_start = i + 1
                pot_unit = m.group("pot")
                cur_unit = m.group("cur")
                continue
            m = _SEG_RE.match(line)
            if m:
                peaks.append({"segment": int(m.group("seg"))})
                continue
            for rx, key in ((_EP_RE, "ep_V"), (_IP_RE, "ip_A"), (_AH_RE, "ah_C")):
                m = rx.match(line)
                if m:
                    if not peaks or peaks[-1].get(key) is not None:
                        peaks.append({"segment": None})
                    peaks[-1][key] = float(m.group("v"))
                    break
            m = _KV_RE.match(line)
            if m and m.group("key") in _HEADER_KEYS:
                header[_HEADER_KEYS[m.group("key")]] = m.group("value")
    if table_start is None:
        raise InputError(f"{p.name}: no 'Potential/, Current/' table found")
    if pot_unit not in _POT_SCALE or cur_unit not in _CUR_SCALE:
        raise InputError(f"{p.name}: unsupported column units {pot_unit!r}/{cur_unit!r}")

    E, I = [], []
    bad = 0
    for line in lines[table_start:]:
        if not line.strip():
            continue
        parts = line.split(",")
        if len(parts) < 2:
            bad += 1
            continue
        try:
            E.append(float(parts[0]))
            I.append(float(parts[1]))
        except ValueError:
            bad += 1
    if not E:
        raise InputError(f"{p.name}: data table is empty")
    E = np.asarray(E, float) * _POT_SCALE[pot_unit]
    I = np.asarray(I, float) * _CUR_SCALE[cur_unit]

    for key in ("scan_rate_V_s", "init_E_V", "high_E_V", "low_E_V", "final_E_V",
                "sample_interval_V", "quiet_time_s"):
        if key in header:
            try:
                header[key] = float(header[key])
            except ValueError:
                header.pop(key)
    if "segments" in header:
        try:
            header["segments"] = int(header["segments"])
        except ValueError:
            header.pop("segments")
    return {"header": header, "potential_V": E, "current_A": I, "peaks": peaks,
            "potential_unit": pot_unit, "current_unit": cur_unit, "skipped_rows": bad,
            "instrument": _instrument_model(lines)}


def _instrument_model(lines) -> str | None:
    for line in lines[:12]:
        if line.strip().lower().startswith("instrument model"):
            return line.split(":", 1)[1].strip() or None
    return None


def load_chi_cv(spec: dict, defaults: dict, base_dir: str | Path) -> CVTrace:
    """Load one CHI export as a :class:`CVTrace` (spec keys as in raw_cv)."""
    base = Path(base_dir)
    fname = spec.get("file") or defaults.get("file")
    if not fname:
        raise InputError(f"sample {spec.get('sample_id')!r}: no 'file' given")
    path = Path(fname) if Path(fname).is_absolute() else base / Path(fname)
    parsed = read_chi_text(path)
    hdr = parsed["header"]
    E, I = parsed["potential_V"], parsed["current_A"]

    sign = spec.get("current_sign", defaults.get("current_sign", "anodic_positive"))
    if sign not in ("anodic_positive", "cathodic_positive"):
        raise InputError(f"unsupported current_sign {sign!r}")
    if sign == "cathodic_positive":
        I = -I

    scan_rate = spec.get("scan_rate_V_s")
    scan_source = "manifest"
    if scan_rate is None:
        scan_rate = hdr.get("scan_rate_V_s")
        scan_source = "header"
    ref = spec.get("reference_id", defaults.get("reference_id"))
    meta = SampleMeta(
        sample_id=str(spec.get("sample_id") or path.stem),
        family_id=spec.get("family_id"),
        composition_label=spec.get("composition_label"),
        composition_x=spec.get("composition_x"),
        composition_basis=spec.get("composition_basis"),
        composition=spec.get("composition") or {},
        scan_rate_V_s=scan_rate,
        temperature_K=spec.get("temperature_K"),
        reference_id=ref,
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
               if k not in {"sample_id", "family_id", "file", "input_type"}},
    )
    meta.extra["instrument_model"] = parsed["instrument"]
    meta.extra["instrument_peaks"] = parsed["peaks"]
    meta.extra["acquisition"] = {k: v for k, v in hdr.items() if k != "scan_rate_V_s"}
    meta.extra["potential_window_V"] = [float(np.min(E)), float(np.max(E))]

    log = [f"loaded CHI export {path.name}: {len(E)} points, potential in "
           f"{parsed['potential_unit']}, current in {parsed['current_unit']}, sign={sign}",
           f"scan rate {scan_rate} V/s (from {scan_source})"]
    if hdr.get("segments"):
        log.append(f"instrument programmed {hdr['segments']} segments")
    if parsed["peaks"]:
        log.append(f"instrument reported {sum(1 for p in parsed['peaks'] if p.get('ep_V') is not None)} "
                   "segment peak(s); kept as auxiliary evidence, not used by the algorithm")
    if parsed["skipped_rows"]:
        log.append(f"{parsed['skipped_rows']} unparsable table row(s) skipped")
    if meta.temperature_K is None:
        log.append("temperature not recorded by the instrument export: default-temperature figures "
                   "are marked assumed")
    return CVTrace(meta=meta, potential_V=E, current_A=I, time_s=None, cycle_id=None, input_log=log)
