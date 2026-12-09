"""Cross-composition global optimisation by dynamic programming (spec 9).

Objective:  J = sum_k U_k(c_k) + lambda * sum_k V_k(c_{k-1}, c_k)

* every stage has an explicit NULL state (abstention) with U = 0;
* a transition that touches NULL contributes V = 0, so continuity is never
  rewarded across a gap and a missing peak is never interpolated into existence;
* continuity is a soft Huber penalty on the half-wave midpoint and separation
  changes, symmetric in sign (no enforced monotonicity or linearity).
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from ..models import NULL_STATE
from ..numerics import huber


class State:
    __slots__ = ("state_id", "stage", "is_null", "pair", "x")

    def __init__(self, state_id, stage, is_null, pair, x):
        self.state_id = state_id
        self.stage = stage
        self.is_null = is_null
        self.pair = pair
        self.x = x

    def __repr__(self):
        return f"State({self.state_id}, stage={self.stage})"


def build_stages(entries: list[dict]) -> list[list[State]]:
    """entries: [{'sample_id', 'x', 'pairs': [PairCandidate,...]}] ordered by x."""
    stages: list[list[State]] = []
    for k, e in enumerate(entries):
        states = [State(NULL_STATE, k, True, None, e["x"])]
        for p in sorted(e["pairs"], key=lambda q: q.pair_id):
            if p.L_eff is None:
                continue
            states.append(State(p.pair_id, k, False, p, e["x"]))
        stages.append(states)
    return stages


def transition(u: State, v: State, cfg) -> float:
    if u.is_null or v.is_null:
        return 0.0
    dx = abs(float(v.x) - float(u.x))
    mid_floor = cfg.volts("global_optimization.midpoint_floor_mV")
    mid_scale = cfg.volts("global_optimization.midpoint_scale_mV_per_fraction")
    sep_floor = cfg.volts("global_optimization.separation_floor_mV")
    sep_scale = cfg.volts("global_optimization.separation_scale_mV_per_fraction")
    delta = float(cfg.get("global_optimization.huber_delta"))
    alpha = float(cfg.get("global_optimization.half_wave_transition_weight"))
    tau_t = float(cfg.get("global_optimization.transition_center"))

    uu = u.pair.u_midpoint_V or 0.0
    uv = v.pair.u_midpoint_V or 0.0
    den_mid = math.sqrt(mid_floor ** 2 + (mid_scale * dx) ** 2 + uu ** 2 + uv ** 2)
    zE = (v.pair.midpoint_V - u.pair.midpoint_V) / den_mid if den_mid > 0 else 0.0

    su = u.pair.u_separation_V or 0.0
    sv = v.pair.u_separation_V or 0.0
    den_sep = math.sqrt(sep_floor ** 2 + (sep_scale * dx) ** 2 + su ** 2 + sv ** 2)
    zD = (v.pair.delta_Ep_V - u.pair.delta_Ep_V) / den_sep if den_sep > 0 else 0.0

    rho = alpha * huber(zE, delta) + (1.0 - alpha) * huber(zD, delta)
    return float(math.exp(-rho) - tau_t)


def _argmax_options(options, tol: float):
    best = max(o[0] for o in options)
    for val, idx in options:
        if val >= best - tol:
            return val, idx
    return options[0]


def solve(stages: list[list[State]], cfg, lam: float | None = None) -> dict:
    """DP with stored predecessors and node-conditioned margins."""
    if not stages:
        return {"selected": {}, "J": 0.0, "margins": {}, "F": [], "B": [], "G": []}
    if lam is None:
        lam = float(cfg.get("scoring.composition_continuity"))
    tol = float(cfg.get("global_optimization.tie_tolerance"))
    n = len(stages)
    F: list[dict] = []
    back: list[dict] = []
    F0 = {s.state_id: (s.pair.unary if not s.is_null else 0.0) for s in stages[0]}
    F.append(F0)
    back.append({})
    for k in range(1, n):
        fk, bk = {}, {}
        prev = stages[k - 1]
        for v in stages[k]:
            uv = 0.0 if v.is_null else float(v.pair.unary)
            options = [(F[k - 1][u.state_id] + lam * transition(u, v, cfg), i)
                       for i, u in enumerate(prev)]
            best_val, best_idx = _argmax_options(options, tol)
            fk[v.state_id] = uv + best_val
            bk[v.state_id] = prev[best_idx].state_id
        F.append(fk)
        back.append(bk)
    last = stages[-1]
    best_last = _argmax_options([(F[-1][s.state_id], i) for i, s in enumerate(last)], tol)
    J = best_last[0]
    sel_ids = [last[best_last[1]].state_id]
    for k in range(n - 1, 0, -1):
        sel_ids.append(back[k][sel_ids[-1]])
    sel_ids.reverse()

    # backward pass: B_k(i) = max_j [lam*V(i,j) + U_{k+1}(j) + B_{k+1}(j)]
    B: list[dict] = [dict() for _ in range(n)]
    B[n - 1] = {s.state_id: 0.0 for s in stages[n - 1]}
    for k in range(n - 2, -1, -1):
        bk = {}
        for u in stages[k]:
            best = None
            for v in stages[k + 1]:
                uv = 0.0 if v.is_null else float(v.pair.unary)
                val = lam * transition(u, v, cfg) + uv + B[k + 1][v.state_id]
                best = val if best is None else max(best, val)
            bk[u.state_id] = best
        B[k] = bk
    G = [dict() for _ in range(n)]
    margins = {}
    for k in range(n):
        g = {s.state_id: F[k][s.state_id] + B[k][s.state_id] for s in stages[k]}
        G[k] = g
        sel = sel_ids[k]
        others = [v for sid, v in g.items() if sid != sel]
        margins[sel] = float(g[sel] - max(others)) if others else None
    return {"selected_ids": sel_ids, "J": float(J), "margins": margins, "F": F, "B": B, "G": G,
            "stages": stages, "lambda": lam}


def selected_ids(stages, result) -> list[str]:
    return list(result["selected_ids"])


def brute_force(stages: list[list[State]], cfg, lam: float | None = None) -> tuple[float, list[list[str]]]:
    """Exhaustive enumeration for validation on small graphs."""
    if lam is None:
        lam = float(cfg.get("scoring.composition_continuity"))
    best = -math.inf
    paths: list[list[str]] = []
    for combo in itertools.product(*stages):
        j = sum((0.0 if s.is_null else float(s.pair.unary)) for s in combo)
        for u, v in zip(combo[:-1], combo[1:]):
            j += lam * transition(u, v, cfg)
        if j > best + 1e-12:
            best = j
            paths = [[s.state_id for s in combo]]
        elif abs(j - best) <= 1e-12:
            paths.append([s.state_id for s in combo])
    return float(best), paths
