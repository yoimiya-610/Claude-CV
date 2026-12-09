"""Numerical CV simulator (semi-integral / convolution method).

Used for
  * synthetic validation data with known ground truth (scan-rate, background,
    double peaks, quasi-reversible separation, irreversible single peaks), and
  * the theoretical reversible peak template used by the shape score.

Method: for linear-sweep semi-infinite diffusion with equal diffusion
coefficients, the surface concentrations follow from the convolution of the
flux with 1/sqrt(t).  The unknown current at the current step is handled
implicitly, which makes the scheme stable and explicit per time step:

    A_k = sum_{m<k} j_m (sqrt(k-m) - sqrt(k-m-1))
    j_k = k_f C* - (k_f + k_b) * alpha * (j_k? -> A_k)   [solved in closed form]

with alpha = 2/sqrt(pi) * sqrt(dt)/sqrt(D) and j the molar flux (mol cm^-2 s^-1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

F_CONST = 96485.33212
R_CONST = 8.314462618


@dataclass
class RedoxSystem:
    E0_V: float
    C_bulk_mol_cm3: float = 1.0e-6
    D_cm2_s: float = 2.4e-5
    k0_cm_s: float = 10.0            # >> mass-transport rate -> reversible
    alpha: float = 0.5
    n: int = 1
    oxidized_initially: bool = False   # Fc (reduced) is the bulk species at low potential


@dataclass
class SimulationResult:
    E_app_V: np.ndarray
    I_A: np.ndarray
    E_eff_V: np.ndarray
    notes: list = field(default_factory=list)

    @property
    def peak_separation_V(self) -> float | None:
        """E_pa - E_pc for the dominant anodic / cathodic peak, or None."""
        from .numerics import find_peaks
        E = self.E_app_V
        v = int(np.argmax(E))
        up = self.I_A[:v + 1]
        down = self.I_A[v:]
        pk_up = find_peaks(up, prominence=0.25 * float(np.max(up) - np.min(up)))["peaks"]
        pk_dn = find_peaks(-down, prominence=0.25 * float(np.max(down) - np.min(down)))["peaks"]
        if pk_up.size == 0 or pk_dn.size == 0:
            return None
        pa = int(pk_up[np.argmax(up[pk_up])])
        pc = int(pk_dn[np.argmin(down[pk_dn])])
        return float(E[pa] - E[v + pc])


def _potential_program(E_start: float, E_vertex: float, v: float, n_points: int,
                       n_cycles: int = 1) -> np.ndarray:
    half = np.linspace(0.0, 1.0, n_points // 2, endpoint=False)
    seg1 = E_start + (E_vertex - E_start) * half
    seg2 = E_vertex + (E_start - E_vertex) * half
    one = np.concatenate([seg1, seg2])
    return np.tile(one, n_cycles)


def simulate_cv(E_program: np.ndarray, system: RedoxSystem, *,
                scan_rate_V_s: float, area_cm2: float, temperature_K: float,
                Ru_ohm: float = 0.0, Ru_iters: int = 12) -> SimulationResult:
    """Simulate I(t) for a given applied-potential program (time ordered)."""
    E = np.asarray(E_program, float)
    n = E.size
    if n < 4:
        raise ValueError("potential program too short")
    dt = float(np.median(np.abs(np.diff(E)))) / max(scan_rate_V_s, 1e-12)
    f = system.n * F_CONST / (R_CONST * temperature_K)
    beta = 2.0 / np.sqrt(np.pi) * np.sqrt(dt)          # Q = beta * (j_k + A_k)
    sq = np.sqrt(np.arange(n + 1, dtype=float))
    steps = np.diff(sq)                     # sqrt(m+1) - sqrt(m)
    Cstar = system.C_bulk_mol_cm3
    if system.oxidized_initially:
        C_O_bulk, C_R_bulk = Cstar, 0.0
    else:
        C_O_bulk, C_R_bulk = 0.0, Cstar
    SQRTD = np.sqrt(system.D_cm2_s)
    j = np.zeros(n)
    I = np.zeros(n)
    E_eff = np.zeros(n)
    notes = []
    prefac = system.n * F_CONST * area_cm2
    k0 = max(system.k0_cm_s, 1e-12)
    reversible = k0 * np.sqrt(np.pi * dt / system.D_cm2_s) > 20.0
    Q_lo = -SQRTD * C_O_bulk
    Q_hi = SQRTD * C_R_bulk
    # bound on the magnitude of the faradaic current (Cottrell-type), used to
    # bracket the ohmic-drop solve
    j_bound = Cstar * math.sqrt(system.D_cm2_s / (math.pi * dt)) * 2.0

    def flux(Ee: float, A_k: float) -> float:
        theta = float(np.clip(f * (Ee - system.E0_V), -80.0, 80.0))
        if reversible:
            e = math.exp(theta)
            Q = (e * C_R_bulk - C_O_bulk) / (1.0 + e) * SQRTD
            return Q / beta - A_k
        # kf = reduction (O + e -> R), kb = oxidation; j > 0 for oxidation
        kf = k0 * math.exp(-system.alpha * theta)
        kb = k0 * math.exp((1.0 - system.alpha) * theta)
        lo, hi = Q_lo, Q_hi
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            CO = C_O_bulk + mid / SQRTD
            CR = C_R_bulk - mid / SQRTD
            jm = mid / beta - A_k
            F = jm - (kb * CR - kf * CO)
            if F > 0:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi) / beta - A_k

    for k in range(n):
        # The step current acts on the last interval [t_{k-1}, t_k]; the
        # convolution therefore sums past intervals m <= k-2 with weight
        # sqrt(k-m) - sqrt(k-m-1) = steps[k-m-1].
        A_k = 0.0
        if k >= 2:
            A_k = float(np.dot(j[:k - 1], steps[k - 1:0:-1]))
        if Ru_ohm <= 0:
            Ee = E[k]
            jk = flux(Ee, A_k)
        else:
            # solve g(Ee) = Ee + I(Ee) * Ru - E_app = 0 by bisection on Ee;
            # g is monotonic because I decreases as Ee increases
            drop = j_bound * prefac * Ru_ohm
            lo, hi = E[k] - drop, E[k] + drop
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                g = mid + flux(mid, A_k) * prefac * Ru_ohm - E[k]
                if g > 0:
                    hi = mid
                else:
                    lo = mid
            Ee = 0.5 * (lo + hi)
            jk = flux(Ee, A_k)
        j[k] = jk
        I[k] = prefac * jk
        E_eff[k] = Ee
    if Ru_ohm > 0:
        notes.append("ohmic drop solved by bisection on E_eff; current uses the full trace")
    return SimulationResult(E_app_V=E, I_A=I, E_eff_V=E_eff, notes=notes)


# ---------------------------------------------------------------------------
# theoretical reversible peak template (shape score)
# ---------------------------------------------------------------------------
_TEMPLATE_CACHE: dict = {}


def reversible_peak_template(temperature_K: float = 298.15, n: int = 1,
                             lead_V: float = 0.60, trail_V: float = 0.40,
                             points: int = 601) -> dict:
    """Normalised anodic peak shape of a reversible one-electron system.

    Returns arrays ``s_V`` (potential offset from the peak) and ``I`` scaled to
    unity at the peak, both in scan direction.  The cathodic template is the
    same curve evaluated at ``-s`` (mirror image through the peak).
    """
    key = (round(temperature_K, 3), int(n), round(lead_V, 4), round(trail_V, 4), int(points))
    if key in _TEMPLATE_CACHE:
        return _TEMPLATE_CACHE[key]
    v = 0.01
    E0 = 0.0
    E = np.linspace(-(lead_V + 0.15), trail_V + 0.15, 4001)
    sysm = RedoxSystem(E0_V=E0, k0_cm_s=1.0e3, n=n)
    res = simulate_cv(E, sysm, scan_rate_V_s=v, area_cm2=1.0, temperature_K=temperature_K)
    I = res.I_A
    pk = int(np.argmax(I))
    Ep = E[pk]
    # resample onto offsets and normalise
    s = np.linspace(-lead_V, trail_V, points)
    Ic = np.interp(Ep + s, E, I)
    peak_val = np.interp(0.0, s, Ic)
    if peak_val == 0 or not np.isfinite(peak_val):
        raise RuntimeError("template generation failed")
    Ic = Ic / peak_val
    out = {"s_V": s, "I": Ic, "E_peak_V": float(Ep), "temperature_K": temperature_K, "n": n}
    _TEMPLATE_CACHE[key] = out
    return out
