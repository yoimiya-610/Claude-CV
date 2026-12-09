"""Scan-direction segmentation and cycle grouping.

The CV is a parametric curve; it is never sorted as a whole.  Branches are
monotonic potential segments between scan reversals and are always kept with
their original sample indices.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..numerics import find_peaks
from ..models import ANODIC, CATHODIC, Branch


@dataclass
class Span:
    start: int          # index into the original trace
    stop: int           # inclusive
    direction: str
    span_V: float


@dataclass
class Segmentation:
    spans: list = field(default_factory=list)
    turning_points: list = field(default_factory=list)
    holds: list = field(default_factory=list)
    notes: list = field(default_factory=list)


def find_turning_points(E: np.ndarray, min_prominence_V: float) -> np.ndarray:
    maxi = find_peaks(E, prominence=min_prominence_V)["peaks"]
    mini = find_peaks(-E, prominence=min_prominence_V)["peaks"]
    return np.unique(np.concatenate([maxi, mini]).astype(int))


def segment_branches(E: np.ndarray, cfg, *, hold_threshold_V: float | None = None) -> Segmentation:
    """Split into monotonic segments between turning points."""
    E = np.asarray(E, float)
    seg = Segmentation()
    if E.size < 3:
        seg.notes.append("too few points to segment")
        return seg
    min_prom = cfg.volts("preprocessing.direction.vertex_min_prominence_mV")
    verts = find_turning_points(E, min_prom)
    seg.turning_points = verts.tolist()
    hold_thr = hold_threshold_V if hold_threshold_V is not None else \
        cfg.volts("preprocessing.direction.hold_threshold_mV")
    min_hold = int(cfg.get("preprocessing.direction.min_hold_points"))
    edges = np.concatenate([[0], verts, [E.size - 1]]).astype(int)
    min_span = cfg.volts("preprocessing.direction.min_branch_span_mV")
    holds = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        # trailing/leading constant-potential stretches (holds) inside the segment
        local_hold = int(np.sum(np.abs(np.diff(E[a:b + 1])) <= hold_thr))
        if local_hold >= min_hold and np.ptp(E[a:b + 1]) <= hold_thr * 2:
            holds.append([int(a), int(b)])
            continue
        span = float(E[b] - E[a])
        if abs(span) < min_span:
            seg.notes.append(f"segment {a}-{b} discarded: span {span * 1000:.1f} mV below minimum")
            continue
        seg.spans.append(Span(int(a), int(b), ANODIC if span > 0 else CATHODIC, abs(span)))
    seg.holds = holds
    if not seg.spans:
        seg.notes.append("no usable monotonic branch found")
    return seg


def build_branches(trace, seg: Segmentation, E_corr: np.ndarray, cfg, cycle_key=None) -> list[Branch]:
    out = []
    for k, sp in enumerate(seg.spans, start=1):
        idx = np.arange(sp.start, sp.stop + 1)
        out.append(Branch(
            branch_id=f"{trace.meta.sample_id}-b{k}",
            cycle_key=cycle_key,
            direction=sp.direction,
            raw_indices=idx,
            E_obs=trace.potential_V[idx].copy(),
            E=E_corr[idx].copy(),
            I=trace.current_A[idx].copy(),
        ))
    return out


def group_cycles(branches: list[Branch], cfg, *, source_type: str, notes: list | None = None) -> list[Branch]:
    """Assign cycle keys; pair an oxidation sweep with the reduction sweep that follows it."""
    notes = notes if notes is not None else []
    pairing = cfg.get("preprocessing.cycle_pairing")
    first_dir = ANODIC if pairing == "anodic_then_cathodic" else CATHODIC
    second_dir = CATHODIC if first_dir == ANODIC else ANODIC
    tol = cfg.volts("preprocessing.stitch_tolerance_mV")
    stitch_mode = cfg.get("preprocessing.stitch_closed_loop")
    do_stitch = stitch_mode == "always" or (stitch_mode == "auto" and source_type == "pdf_vector")

    # optional closed-loop stitching: the trace ends where it started, so the
    # final partial branch completes the first partial branch of the same direction
    if do_stitch and len(branches) >= 2:
        first, last = branches[0], branches[-1]
        if first.direction == second_dir and last.direction == first_dir \
                and abs(first.E_obs[0] - last.E_obs[-1]) <= tol \
                and abs(first.E_obs[-1] - last.E_obs[0]) <= tol:
            merged = Branch(
                branch_id=f"{last.branch_id}+{first.branch_id}",
                cycle_key=None,
                direction=first_dir,
                raw_indices=np.concatenate([last.raw_indices, first.raw_indices]),
                E_obs=np.concatenate([last.E_obs, first.E_obs]),
                E=np.concatenate([last.E, first.E]),
                I=np.concatenate([last.I, first.I]),
                partial=False,
                stitched=True,
                notes=["closed-loop stitch of first and last segment"],
            )
            branches = [merged] + branches[1:-1]
            notes.append("closed-loop stitching applied to first/last segments")

    used = set()
    cycle = 0
    for i, b in enumerate(branches):
        if b.cycle_key is not None or id(b) in used:
            continue
        if b.direction == first_dir:
            partner = None
            for j in range(i + 1, len(branches)):
                cand = branches[j]
                if id(cand) in used:
                    continue
                if cand.direction == second_dir:
                    partner = (j, cand)
                    break
                # another sweep of the same direction intervenes: not the same cycle
                break
            if partner is not None:
                j, other = partner
                cycle += 1
                b.cycle_key = cycle
                other.cycle_key = cycle
                used.add(id(b))
                used.add(id(other))
            else:
                notes.append(f"branch {b.branch_id} has no {second_dir} partner")
                used.add(id(b))
    for b in branches:
        if b.cycle_key is None:
            notes.append(f"branch {b.branch_id} is not part of a complete cycle")
    return branches
