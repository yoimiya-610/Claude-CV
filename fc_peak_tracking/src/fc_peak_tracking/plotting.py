"""Figures (spec 13.4).

Formal figure (``annotated``): the measured curve only, with red filled markers
for an accepted Fc oxidation peak and green filled markers for an accepted Fc+
reduction peak; hollow markers for review / single-peak / low-confidence
results; nothing invented for rejected samples.

Diagnostic figure: branches, background estimates, residuals, all candidate ids,
shoulder hints and competing pairs.  Kept separate so the formal figure cannot
be misread.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .models import (ANODIC, STATUS_ACCEPTED, STATUS_REJECTED, STATUS_REVIEW,  # noqa: E402
                     STATUS_SINGLE)


def _save(fig, outdir: Path, stem: str, cfg) -> list[str]:
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    dpi = int(cfg.get("output.dpi"))
    for fmt in cfg.get("output.figure_formats"):
        p = outdir / f"{stem}.{fmt}"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        paths.append(str(p))
    plt.close(fig)
    return paths


def _status_marker(record, cfg) -> tuple[bool, str]:
    filled = record["assignment_status"] == STATUS_ACCEPTED
    if not filled and not cfg.get("output.use_hollow_for_review"):
        filled = True
    return filled, record["assignment_status"]


def plot_annotated(local, record, cfg, outdir: Path) -> list[str]:
    ox_color = cfg.get("output.oxidation_color")
    red_color = cfg.get("output.reduction_color")
    filled, status = _status_marker(record, cfg)
    fig, ax = plt.subplots(figsize=(6.4, 5.8))
    # the annotation block lives in its own strip below the axes so that it can never
    # cover a trace, a peak marker or a competing candidate
    fig.subplots_adjust(bottom=0.34)
    trace = local.trace
    if trace is None:
        plt.close(fig)
        return []
    E, I = trace.potential_V, trace.current_A
    scale, unit = _current_scale(I)
    ax.plot(E, I / scale, color="0.72", lw=0.9, label="raw trace")
    prim = [b for b in local.branches if b.cycle_key == local.primary_cycle]
    for b in prim:
        idx = b.raw_indices
        ax.plot(trace.potential_V[idx], trace.current_A[idx] / scale, color="0.15", lw=1.2,
                label="analysed cycle" if b is prim[0] else None)

    ms, mew = 8.0, 1.6
    pair = record.get("selected_candidate") or {}
    if pair and status in (STATUS_ACCEPTED, STATUS_REVIEW):
        for cid, color, lbl in ((_cid(local, pair.get("pair_id"), "ox"), ox_color, "Fc oxidation"),
                                (_cid(local, pair.get("pair_id"), "red"), red_color, "Fc$^+$ reduction")):
            c = local.candidate_by_id(cid) if cid else None
            if c is None or c.raw_E_V is None:
                continue
            ax.plot([c.raw_E_V], [c.raw_I_A / scale], marker="o", ms=ms, mew=mew,
                    mfc=color if filled else "none", mec=color, label=lbl, ls="none", zorder=5)
    single = record.get("single_peak_candidate")
    if single:
        color = ox_color if single["branch"] == ANODIC else red_color
        ax.plot([single["E_V"]], [np.interp(single["E_V"], E, I) / scale], marker="o", ms=ms, mew=mew,
                mfc="none", mec=color, ls="none", zorder=5,
                label=f"single {'oxidation' if single['branch'] == ANODIC else 'reduction'} peak")

    meta = local.meta
    lines = [f"{meta.sample_id}" + (f"  |  {meta.family_id}" if meta.family_id else ""),
             f"composition {meta.composition_label or '-'}   scan rate "
             f"{'-' if meta.scan_rate_V_s is None else f'{meta.scan_rate_V_s * 1000:g} mV/s'}   "
             f"cycle {local.primary_cycle}"]
    if record.get("E_pa_V") is not None:
        lines.append(f"E_pa {record['E_pa_V']:.3f} V   E_pc {record['E_pc_V']:.3f} V")
        lines.append(f"ΔEp {record['delta_Ep_V'] * 1000:.1f} mV   "
                     f"E1/2{' ' if record.get('E_half_V') is not None else '(tentative) '}"
                     f"{record['candidate_midpoint_V']:.3f} V")
        sc = (record.get("selected_candidate") or {}).get("effective_score")
        if sc is not None:
            lines.append(f"heuristic score {sc:.2f} (not a probability)")
    lines.append(f"status {status} | confidence {record['confidence_level']}")
    if status == STATUS_REJECTED:
        lines.append("No reliable Fc pair")
    ref = meta.reference_id or "as_exported"
    lines.append(f"reference {ref}")
    fig.text(0.02, 0.012, "\n".join(lines), va="bottom", ha="left", fontsize=7.5,
             family="monospace",
             bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.95))
    ax.set_xlabel("potential / V")
    ax.set_ylabel(f"current / {unit}")
    ax.axhline(0, color="0.8", lw=0.6, zorder=0)
    ax.legend(loc="lower right", fontsize=7, frameon=True)
    ax.set_title(f"{meta.sample_id} — {_status_title(status)}", fontsize=9)
    return _save(fig, outdir, f"{meta.sample_id}_annotated", cfg)


def _status_title(status: str) -> str:
    return {
        STATUS_ACCEPTED: "accepted Fc/Fc+ pair",
        STATUS_REVIEW: "candidate pair — needs review",
        STATUS_SINGLE: "single peak only",
        STATUS_REJECTED: "no reliable Fc pair",
    }.get(status, status)


def _cid(local, pair_id, side: str):
    p = local.pair_by_id(pair_id) if pair_id else None
    if p is None:
        return None
    return p.ox_id if side == "ox" else p.red_id


def _current_scale(I: np.ndarray) -> tuple[float, str]:
    m = float(np.nanmax(np.abs(I))) if I.size else 0.0
    if m >= 1e-3:
        return 1e-3, "mA"
    if m >= 1e-6:
        return 1e-6, "µA"
    if m >= 1e-9:
        return 1e-9, "nA"
    return 1.0, "A"


def plot_diagnostics(local, record, cfg, outdir: Path) -> list[str]:
    if not cfg.get("output.diagnostic_plots"):
        return []
    ox_color = cfg.get("output.oxidation_color")
    red_color = cfg.get("output.reduction_color")
    prim = [b for b in local.branches if b.cycle_key == local.primary_cycle]
    if not prim:
        return []
    fig, axes = plt.subplots(len(prim), 1, figsize=(7.2, 2.8 * len(prim)), squeeze=False)
    scale, unit = _current_scale(local.trace.current_A if local.trace is not None else np.array([]))
    for ax, b in zip(axes[:, 0], sorted(prim, key=lambda x: x.direction != ANODIC)):
        color = ox_color if b.direction == ANODIC else red_color
        if b.grid_E is None:
            continue
        ax.plot(b.grid_E, b.smooth_I / scale, color="0.2", lw=1.1, label="smoothed")
        if b.baseline is not None:
            ax.plot(b.grid_E, b.baseline * b.sign / scale, color="tab:orange", lw=1.0, label="baseline")
        if b.baseline_alt is not None:
            ax.plot(b.grid_E, b.baseline_alt * b.sign / scale, color="tab:orange", lw=0.8, ls=":",
                    label=f"alt baseline ({b.baseline_alt_method})")
        band = local.primary_candidates(b.direction)
        for c in band:
            y_plot = (c.I_total_A * b.sign) / scale
            ax.plot([c.E_peak_V], [y_plot], marker="^", ms=6, mfc="none", mec=color, ls="none")
            ax.annotate(c.candidate_id.split("-")[-1], (c.E_peak_V, y_plot),
                        textcoords="offset points", xytext=(3, 6), fontsize=6.5, color=color)
        for h in b.shoulder_hints or []:
            ax.axvline(h["E_V"], color="0.6", lw=0.6, ls="--")
        ax.set_ylabel(f"current / {unit}")
        ax.set_title(f"{b.branch_id} ({b.direction}) — {b.baseline_method}, "
                     f"noise {_fmt_engine(b.noise_A, scale)} {unit}, "
                     f"{'reliable' if b.noise_reliable else 'UNRELIABLE'}", fontsize=8)
        ax.legend(fontsize=6.5, loc="best")
    axes[-1, 0].set_xlabel("potential / V")
    lines = []
    for p in sorted(local.pairs, key=lambda q: -(q.L_eff if q.L_eff is not None else -1))[:5]:
        lines.append(f"{p.pair_id}: {p.E_pa_V:.3f}/{p.E_pc_V:.3f} V  ΔEp {p.delta_Ep_V * 1000:.0f} mV  "
                     f"L_eff {p.L_eff if p.L_eff is None else round(p.L_eff, 3)}  q {p.q:.2f}")
    if local.nonconventional_pairs:
        lines.append(f"{len(local.nonconventional_pairs)} non-conventional combination(s) kept in tables")
    if local.pruned_pairs:
        lines.append(f"{local.pruned_pairs} pair(s) pruned by the configured cap")
    fig.text(0.01, 0.01, "\n".join(lines) or "no pair candidates", fontsize=6.5, family="monospace",
             va="bottom")
    fig.suptitle(f"{local.meta.sample_id} diagnostics", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    return _save(fig, outdir, f"{local.meta.sample_id}_diagnostics", cfg)


def _fmt_engine(v, scale):
    return "n/a" if v is None else f"{v / scale:.3g}"


def plot_family(family, records: list[dict], cfg, outdir: Path) -> list[str]:
    if not cfg.get("output.family_plots") or not family or not family.tracked:
        return []
    xs, mids, errs, colors, labels = [], [], [], [], []
    dxs, dsep, dcolors = [], [], []
    for r in records:
        x = r.get("composition_x")
        if x is None or r["assignment_status"] not in (STATUS_ACCEPTED, STATUS_REVIEW):
            continue
        mid = r.get("candidate_midpoint_V")
        if mid is None:
            continue
        xs.append(x)
        mids.append(mid)
        sel = r.get("selected_candidate") or {}
        errs.append(0.0)
        colors.append(cfg.get("output.oxidation_color") if r["assignment_status"] == STATUS_ACCEPTED
                      else "0.4")
        labels.append(r["sample_id"])
        dxs.append(x)
        dsep.append(r["delta_Ep_V"] * 1000.0)
        dcolors.append(colors[-1])
    if not xs:
        return []
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.4))
    a1.plot(xs, mids, ls="none", marker="o", mfc="white", mec="0.5")
    for x, m, c, l in zip(xs, mids, colors, labels):
        a1.plot([x], [m], marker="o", ms=7, mfc=c, mec=c)
        a1.annotate(l, (x, m), textcoords="offset points", xytext=(0, 7), fontsize=6, ha="center")
    a1.set_xlabel("composition variable x")
    a1.set_ylabel("candidate midpoint / V")
    a1.set_title("half-wave midpoint (soft trend, not fitted)", fontsize=8)
    a2.plot(dxs, dsep, ls="none", marker="o", mfc="white", mec="0.5")
    for x, d, c in zip(dxs, dsep, dcolors):
        a2.plot([x], [d], marker="o", ms=7, mfc=c, mec=c)
    a2.axhspan(40, 90, color="0.9", zorder=0, label="initial 'strong support' band")
    a2.set_xlabel("composition variable x")
    a2.set_ylabel("ΔEp / mV")
    a2.set_title("peak separation", fontsize=8)
    a2.legend(fontsize=6.5)
    fig.suptitle(f"family {family.family_id}", fontsize=9)
    fig.tight_layout()
    return _save(fig, outdir, f"family_{family.family_id}", cfg)
