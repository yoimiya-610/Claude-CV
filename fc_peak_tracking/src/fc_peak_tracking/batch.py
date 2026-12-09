"""Batch orchestration: manifest -> per-sample analysis -> family tracking -> files.

A failing sample never aborts the batch: it becomes an ``error`` record with a
traceable message.
"""
from __future__ import annotations

import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .assignment.confidence import finalize_assignment
from .config import Config
from .io.raw_cv import load_manifest, load_raw_cv
from .models import STATUS_ERROR
from .plotting import plot_annotated, plot_diagnostics, plot_family
from .reporting import (records_for_output, write_json_outputs, write_markdown_reports,
                        write_pair_candidates, write_peak_candidates, write_summary)
from .workflow import (analyze_cv, composition_outlier_flags, family_groups, track_family)


def load_samples(manifest_path: str | Path) -> tuple[list, list]:
    """Load every sample; a broken entry becomes a failure record, never an abort."""
    from .io.chi_text import load_chi_cv
    from .io.pdf_vector import load_pdf_cv

    path = Path(manifest_path)
    man = load_manifest(path)
    defaults = man.get("defaults", {}) or {}
    base = path.parent
    root_hint = man.get("root") or man.get("dataset_root")
    if root_hint:
        root_path = Path(str(root_hint))
        base = root_path if root_path.is_absolute() else (base / root_path)
    traces, failures = [], []
    for spec in man["samples"]:
        merged = dict(defaults)
        merged.update(spec)
        kind = merged.get("input_type", "csv")
        try:
            if kind in ("csv", "tsv", "raw"):
                traces.append(load_raw_cv(spec, defaults, base))
            elif kind in ("chi", "chi_text", "chi760e"):
                traces.append(load_chi_cv(merged, defaults, base))
            elif kind in ("pdf", "pdf_vector"):
                traces.append(load_pdf_cv(merged, base))
            else:
                raise ValueError(f"unknown input_type {kind!r}")
        except Exception as exc:  # noqa: BLE001 - isolate the failing sample
            failures.append((spec, f"{type(exc).__name__}: {exc}"))
    return traces, failures


def run_batch(manifest_path, cfg: Config, outdir: str | Path, *, write_figures: bool = True,
              progress=None) -> dict:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    figdir = out / "figures"
    logs = [f"PG-RPT {__version__} run at {datetime.now(timezone.utc).isoformat()}",
            f"python {sys.version.split()[0]} on {platform.platform()}",
            f"config sources: {', '.join(cfg.sources)}"]
    if cfg.overrides:
        logs.append("overrides: " + ", ".join(cfg.overrides))
    traces, failures = load_samples(manifest_path)
    logs.append(f"{len(traces)} sample(s) loaded from {manifest_path}")
    if failures:
        logs.append(f"{len(failures)} sample(s) could not be loaded and are reported as errors")
    by_id = {t.meta.sample_id: t for t in traces}

    locals_by_id = {}
    for t in traces:
        blank = None
        if t.meta.blank_sample_id and t.meta.blank_sample_id in by_id:
            blank = by_id[t.meta.blank_sample_id]
        try:
            res = analyze_cv(t, cfg, blank=blank)
        except Exception as exc:  # noqa: BLE001 - isolate a broken sample
            from .models import LocalResult
            res = LocalResult(meta=t.meta, ok=False, error=f"{type(exc).__name__}: {exc}")
        locals_by_id[t.meta.sample_id] = res
        logs.extend(t.input_log)
        if res.error:
            logs.append(f"{t.meta.sample_id}: ERROR {res.error}")
        else:
            logs.append(f"{t.meta.sample_id}: {len(res.candidates)} candidates, {len(res.pairs)} pairs, "
                        f"primary cycle {res.primary_cycle}")
        if progress:
            progress(t.meta.sample_id)

    from .models import LocalResult, SampleMeta
    failed_ids = []
    for spec, err in failures:
        sid = str(spec.get("sample_id") or f"unreadable:{spec.get('file')}")
        meta = SampleMeta(sample_id=sid, family_id=spec.get("family_id"),
                          composition_label=spec.get("composition_label"),
                          composition_x=spec.get("composition_x"),
                          composition_basis=spec.get("composition_basis"),
                          scan_rate_V_s=spec.get("scan_rate_V_s"),
                          temperature_K=spec.get("temperature_K"),
                          reference_id=spec.get("reference_id"),
                          source_type=spec.get("source_type", "instrument_raw"),
                          source_file=str(spec.get("file")))
        locals_by_id[sid] = LocalResult(meta=meta, ok=False, error=err)
        failed_ids.append(sid)
        logs.append(f"{sid}: ERROR {err}")
        if progress:
            progress(sid)

    families = []
    family_records = {}
    outlier_flags: dict = {}
    for fam_id, group in family_groups([locals_by_id[t.meta.sample_id] for t in traces]).items():
        fr = track_family(group, None, cfg) if len(group) > 1 else track_family(group, None, cfg)
        families.append(fr)
        for r in group:
            family_records[r.meta.sample_id] = fr
        of = composition_outlier_flags(group, fr, cfg)
        outlier_flags.update(of)
        logs.append(f"family {fam_id}: tracked={fr.tracked} members={len(group)} "
                    f"{'| ' + '; '.join(fr.notes) if fr.notes else ''}")

    records = []
    for sid in [t.meta.sample_id for t in traces] + failed_ids:
        local = locals_by_id[sid]
        fr = family_records.get(sid)
        extra = []
        if sid in outlier_flags:
            extra.append(outlier_flags[sid])
        rec = finalize_assignment(local, fr, cfg, extra_flags=extra)
        rec["_family"] = fr.family_id if fr else None
        records.append(rec)

    ordered = sorted(records, key=lambda r: (r["family_id"] or "", r["composition_x"]
                                             if r["composition_x"] is not None else -1, r["sample_id"]))
    provenance = cfg.provenance()
    provenance.update({"package_version": __version__,
                       "generated_utc": datetime.now(timezone.utc).isoformat(),
                       "manifest": str(manifest_path)})
    paths = {
        "summary": str(write_summary(out, ordered, cfg, provenance)),
        "peak_candidates": str(write_peak_candidates(out, ordered)),
        "pair_candidates": str(write_pair_candidates(out, records_for_output(ordered, locals_by_id))),
    }
    paths.update(write_json_outputs(out, ordered, [f.__dict__ for f in families], provenance, cfg, logs))
    paths.update(write_markdown_reports(out, ordered, [f.__dict__ for f in families], cfg, provenance))

    if write_figures:
        figs = []
        for rec in ordered:
            local = locals_by_id[rec["sample_id"]]
            if rec["assignment_status"] == STATUS_ERROR or local.trace is None:
                continue
            try:
                figs += plot_annotated(local, rec, cfg, figdir)
                figs += plot_diagnostics(local, rec, cfg, figdir)
            except Exception as exc:  # noqa: BLE001 - a figure must not break the batch
                logs.append(f"{rec['sample_id']}: figure failed ({type(exc).__name__}: {exc})")
        for fr in families:
            members = [r for r in ordered if r["_family"] == fr.family_id]
            try:
                figs += plot_family(fr, members, cfg, figdir)
            except Exception as exc:  # noqa: BLE001
                logs.append(f"family {fr.family_id}: figure failed ({type(exc).__name__}: {exc})")
        paths["figures"] = figs
        (out / "processing_log.txt").write_text("\n".join(logs) + "\n", encoding="utf-8")

    counts: dict = {}
    for r in ordered:
        counts[r["assignment_status"]] = counts.get(r["assignment_status"], 0) + 1
    return {"outdir": str(out), "n_samples": len(ordered), "status_counts": counts,
            "paths": paths, "records": ordered, "families": families, "locals": locals_by_id,
            "log": logs}
