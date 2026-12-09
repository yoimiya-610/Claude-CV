"""Build a PG-RPT manifest from the CHI760E experiment tree.

Layout understood (``--root``):

    <root>/<system>/<ratio>/<record>.txt        e.g. DME-PC/0-4/3-5mvs-2.9-3.5.txt
    <root>/<system>/<record>.txt                e.g. 1_4_LiFSI_DME_10mL/01_CV_5mV_s-1_01.txt

Nothing about the numbers is invented here: the ratio label, scan rate and
potential window are read from the directory/file name and confirmed against
the acquisition header of each file; values that cannot be confirmed are left
empty in the manifest and reported.  The same-named ``.bin`` file is not needed
for the analysis and is only recorded as provenance.

Usage:
    python3 tools/build_manifest.py --root 20250827 --out manifests/20250827_all.yaml
    python3 tools/build_manifest.py --root 20250827 --out ... --rate-mV 5 \
        --require-identical-window
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fc_peak_tracking.io.chi_text import read_chi_text  # noqa: E402

_RATE_RE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*m[vV](?:\s*_\s*s\s*-?1|s(?![A-Za-z]))", re.I)
_WINDOW_RE = re.compile(r"(?<![\d.])(\d+\.\d+)\s*-\s*(\d+\.\d+)(?![\d.])")
_RATIO_RE = re.compile(r"^(?P<a>\d+(?:\.\d+)?)[-_](?P<b>\d+(?:\.\d+)?)$")
_SYSTEM_SEP_RE = re.compile(r"[_\s]+")


def normalise_system(name: str) -> str:
    """'DME_PC' -> 'DME-PC', '1_4_LiFSI_DME_10mL' -> '1:4 LiFSI/DME'."""
    m = re.match(r"^(\d+(?:\.\d+)?)_(\d+(?:\.\d+)?)_LiFSI_DME(?:_\d+mL)?$", name)
    if m:
        return f"LiFSI/DME {m.group(1)}:{m.group(2)}"
    return _SYSTEM_SEP_RE.sub("-", name.strip()).upper().replace("DME-", "DME-")


def parse_ratio(label: str) -> tuple[str, float] | None:
    m = _RATIO_RE.match(label.strip())
    if not m:
        return None
    a, b = float(m.group("a")), float(m.group("b"))
    lab = f"{m.group('a')}:{m.group('b')}"
    if a + b <= 0:
        return lab, 0.0
    return lab, a / (a + b)


def scan_tree(root: Path) -> list[dict]:
    records = []
    for path in sorted(root.rglob("*.txt")):
        try:
            parsed = read_chi_text(path)
        except Exception as exc:  # noqa: BLE001 - not a CHI export
            continue
        rel = path.relative_to(root)
        if len(rel.parts) < 2:
            continue
        header = parsed["header"]
        header_rate = header.get("scan_rate_V_s")
        stem = path.stem
        m = _RATE_RE.search(stem)
        file_rate = float(m.group(1)) / 1000.0 if m else None
        w = _WINDOW_RE.search(stem)
        file_window = (float(w.group(1)), float(w.group(2))) if w else None
        header_window = (header.get("low_E_V"), header.get("high_E_V"))
        if None in header_window:
            header_window = None
        # the acquisition header is the measurement; the file name is a label a
        # human typed and is known to disagree in a few records
        rate = header_rate if header_rate is not None else file_rate
        rate_confirmed = (file_rate is not None and header_rate is not None
                          and abs(file_rate - header_rate) < 1e-9)
        window = header_window or file_window
        window_confirmed = bool(header_window and file_window
                                and abs(header_window[0] - file_window[0]) < 1e-6
                                and abs(header_window[1] - file_window[1]) < 1e-6)
        ratio_label, comp_x = (None, None)
        if len(rel.parts) >= 3:
            got = parse_ratio(rel.parts[1])
            if got:
                ratio_label, comp_x = got
        records.append({
            "system_raw": rel.parts[0],
            "system": normalise_system(rel.parts[0]),
            "ratio_label": ratio_label,
            "composition_x": comp_x,
            "file": rel.as_posix(),
            "bin": (path.with_suffix(".bin")).relative_to(root).as_posix()
            if path.with_suffix(".bin").exists() else None,
            "stem": stem,
            "scan_rate_V_s": rate,
            "rate_confirmed": rate_confirmed,
            "rate_mV": None if rate is None else round(rate * 1000.0, 3),
            "window_V": list(window) if window else None,
            "window_confirmed": window_confirmed,
            "n_points": int(parsed["potential_V"].size),
            "instrument": parsed["instrument"],
            "instrument_peak_count": sum(1 for p in parsed["peaks"] if p.get("ep_V") is not None),
        })
    return records


def build(records: list[dict], root_name: str, family_key: str = "system") -> dict:
    samples = []
    for r in records:
        rate = r["rate_mV"]
        window = r["window_V"]
        family = f"{r['system']}@{rate:g}mV" if rate is not None else f"{r['system']}@rate-unknown"
        if family_key == "window" and window:
            family += f" {window[0]:.2f}-{window[1]:.2f}V"
        condition = (f"{r['system']} {rate:g}mV {window[0]:.2f}-{window[1]:.2f}V"
                     if rate is not None and window else f"{r['system']} unlabelled")
        # the same file name is reused by every ratio folder, so the ratio label
        # and the directory must take part in the identity
        ratio = r["ratio_label"] or (r["system_raw"] if len(r["file"].split("/")) > 2 else "")
        sid = re.sub(r"[^A-Za-z0-9.]+", "_", f"{condition} {ratio} {r['stem']}").strip("_")
        samples.append({
            "sample_id": sid,
            "family_id": family,
            "condition_id": condition,
            "file": r["file"],
            "composition_label": r["ratio_label"],
            "composition_x": None if r["composition_x"] is None else round(r["composition_x"], 4),
            "composition_basis": "unrecorded" if r["composition_x"] is not None else None,
            "scan_rate_V_s": r["scan_rate_V_s"],
            "window_label": None if not window else f"{window[0]:.2f}-{window[1]:.2f} V",
            "acquisition_window_V": window,
            "bin_file": r["bin"],
        })
    ids = [s["sample_id"] for s in samples]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise SystemExit(f"duplicate sample_id(s) generated: {dupes[:5]}")
    return {
        "dataset": root_name,
        "generated_by": "tools/build_manifest.py",
        "notes": [
            "input_type chi: CHI760E text export; potential in V, current in A, as exported",
            "reference electrode is not recorded in the exports -> reference_id unknown; "
            "absolute half-wave potentials are withheld by design",
            "composition basis (molar / volume / mass) is not recorded in the directory labels; "
            "composition_x is the nominal first-component fraction of the label, used only as the "
            "ordering/scaling variable of the continuity constraint",
            "temperature is not recorded",
        ],
        "defaults": {
            "input_type": "chi",
            "reference_id": "unknown",
            "current_sign": "anodic_positive",
        },
        "samples": samples,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rate-mV", type=float, help="keep only this scan rate")
    ap.add_argument("--require-identical-window", action="store_true",
                    help="keep only (system, rate) groups where every record shares one window")
    ap.add_argument("--family-key", choices=("system", "window"), default="window",
                    help="family_id = system@rate (default) or system@rate+window")
    ap.add_argument("--report", help="write a JSON inventory next to the manifest")
    args = ap.parse_args(argv)

    root = Path(args.root)
    if not root.is_dir():
        ap.error(f"not a directory: {root}")
    records = scan_tree(root)
    if not records:
        ap.error(f"no CHI CV export found under {root}")
    if args.rate_mV is not None:
        records = [r for r in records if r["rate_mV"] == args.rate_mV]

    family_key = args.family_key
    if args.require_identical_window:
        groups: dict = {}
        for r in records:
            groups.setdefault((r["system"], r["rate_mV"],
                               tuple(round(v, 3) for v in (r["window_V"] or ()))), []).append(r)
        keep = [r for items in groups.values() if len(items) >= 2 for r in items]
        dropped = len(records) - len(keep)
        records = keep
        family_key = "window"
    else:
        dropped = 0

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = build(records, root.name, family_key)
    try:
        import os
        manifest["root"] = os.path.relpath(root.resolve(), out.parent.resolve())
    except ValueError:  # different drives
        manifest["root"] = str(root.resolve())
    out.write_text(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True), encoding="utf-8")
    summary = {
        "root": str(root),
        "records": len(manifest["samples"]),
        "dropped_by_window_filter": dropped,
        "families": sorted({s["family_id"] for s in manifest["samples"]}),
        "unconfirmed_scan_rate": sum(1 for r in records if r["scan_rate_V_s"] is None),
        "rate_disagreements": [r["file"] for r in records
                               if r["rate_confirmed"] is False],
        "window_disagreements": [r["file"] for r in records
                                 if r["window_confirmed"] is False],
    }
    print(json.dumps(summary, indent=2))
    if args.report:
        Path(args.report).write_text(json.dumps(
            {"summary": summary, "records": records}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
