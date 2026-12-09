"""Data models shared by all modules.

Units: potentials in V, currents in A, charge in C, time in s.
Optional quantities that are unknown are ``None`` (serialised as JSON null),
never 0.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import numpy as np

ANODIC = "anodic"
CATHODIC = "cathodic"

STATUS_ACCEPTED = "accepted"
STATUS_REVIEW = "review"
STATUS_SINGLE = "single_peak"
STATUS_REJECTED = "rejected"
STATUS_ERROR = "error"

NULL_STATE = "NULL"


def clean(value: Any) -> Any:
    """Convert numpy scalars / NaN to JSON-safe python values (NaN -> None)."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return [clean(v) for v in value.tolist()]
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return None if (math.isnan(v) or math.isinf(v)) else v
    return value


@dataclass
class SampleMeta:
    sample_id: str
    family_id: Optional[str] = None
    composition_label: Optional[str] = None
    composition_x: Optional[float] = None
    composition_basis: Optional[str] = None          # molar | volume | mass | ...
    composition: dict = field(default_factory=dict)
    scan_rate_V_s: Optional[float] = None
    temperature_K: Optional[float] = None
    reference_id: Optional[str] = None
    fc_concentration_mol_L: Optional[float] = None
    uncompensated_resistance_ohm: Optional[float] = None
    ru_compensated_fraction: Optional[float] = None  # fraction already compensated by the potentiostat
    ru_source: Optional[str] = None
    electrode_area_cm2: Optional[float] = None
    blank_sample_id: Optional[str] = None
    source_type: str = "instrument_raw"              # instrument_raw | pdf_vector | synthetic
    source_file: Optional[str] = None
    current_unit_known: bool = True
    selected_cycle: Optional[int] = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return clean(asdict(self))


@dataclass
class CVTrace:
    """A CV as a parametric curve (E(t), I(t)) in original sampling order."""
    meta: SampleMeta
    potential_V: np.ndarray
    current_A: np.ndarray
    time_s: Optional[np.ndarray] = None
    cycle_id: Optional[np.ndarray] = None
    input_log: list = field(default_factory=list)

    def __post_init__(self):
        self.potential_V = np.asarray(self.potential_V, dtype=float)
        self.current_A = np.asarray(self.current_A, dtype=float)
        if self.time_s is not None:
            self.time_s = np.asarray(self.time_s, dtype=float)
        if self.cycle_id is not None:
            self.cycle_id = np.asarray(self.cycle_id)

    def __len__(self) -> int:
        return int(self.potential_V.size)


@dataclass
class Branch:
    """One monotonic sweep segment, kept in original order plus processed grid data."""
    branch_id: str
    cycle_key: Optional[int]
    direction: str                     # anodic | cathodic
    raw_indices: np.ndarray            # indices into the original trace (time order)
    E_obs: np.ndarray                  # observed potential (time order)
    E: np.ndarray                      # potential after optional iR correction (time order)
    I: np.ndarray                      # current, anodic positive (time order)
    sample_id: str = ""
    partial: bool = False
    stitched: bool = False
    notes: list = field(default_factory=list)
    # processed (ascending potential grid)
    grid_E: Optional[np.ndarray] = None
    grid_I: Optional[np.ndarray] = None
    runs: list = field(default_factory=list)          # contiguous [start, stop) runs on the grid
    smooth_I: Optional[np.ndarray] = None
    baseline: Optional[np.ndarray] = None
    baseline_alt: Optional[np.ndarray] = None
    baseline_method: Optional[str] = None
    baseline_alt_method: Optional[str] = None
    baseline_reliable: bool = False
    noise_A: Optional[float] = None
    noise_reliable: bool = False
    noise_basis: Optional[str] = None
    native_step_V: Optional[float] = None
    scan_rate_V_s: Optional[float] = None
    shoulder_hints: list = field(default_factory=list)
    smoothing_positions: dict = field(default_factory=dict)   # window label -> peak position found
    pruned_candidates: int = 0

    @property
    def sign(self) -> float:
        """Orientation factor: peaks point upward in sign * I."""
        return 1.0 if self.direction == ANODIC else -1.0

    @property
    def span_V(self) -> float:
        return float(np.nanmax(self.E) - np.nanmin(self.E)) if self.E.size else 0.0

    def summary(self) -> dict:
        return clean({
            "branch_id": self.branch_id, "cycle_key": self.cycle_key, "direction": self.direction,
            "n_points": int(self.raw_indices.size),
            "raw_index_first": int(self.raw_indices[0]) if self.raw_indices.size else None,
            "raw_index_last": int(self.raw_indices[-1]) if self.raw_indices.size else None,
            "E_min_V": float(np.nanmin(self.E)) if self.E.size else None,
            "E_max_V": float(np.nanmax(self.E)) if self.E.size else None,
            "partial": self.partial, "stitched": self.stitched,
            "native_step_V": self.native_step_V,
            "noise_A": self.noise_A, "noise_reliable": self.noise_reliable, "noise_basis": self.noise_basis,
            "baseline_method": self.baseline_method, "baseline_alt_method": self.baseline_alt_method,
            "baseline_reliable": self.baseline_reliable,
            "shoulder_hints": self.shoulder_hints, "notes": self.notes,
        })


@dataclass
class PeakCandidate:
    sample_id: str
    candidate_id: str
    branch: str
    branch_id: str
    cycle_id: Optional[int]
    peak_type: str                     # observed | shoulder | fitted
    E_peak_V: float
    raw_index: Optional[int]
    raw_E_V: Optional[float]
    raw_I_A: Optional[float]
    I_total_A: Optional[float]         # smoothed total current at E_peak (physical sign)
    baseline_A: Optional[float]
    I_res_A: Optional[float]           # background-corrected current (physical sign), None if unknown
    prominence_A: float                # orientation-positive
    snr: Optional[float]
    width_V: Optional[float]
    left_width_V: Optional[float]      # towards lower potential
    right_width_V: Optional[float]     # towards higher potential
    asymmetry: Optional[float]         # trailing / leading width in scan direction
    shape_score: Optional[float] = None
    shape_width_stretch: Optional[float] = None
    shape_missing_reason: Optional[str] = None
    Q_C: Optional[float] = None
    E_uncertainty_V: Optional[float] = None
    in_raw_signal: bool = True
    in_residual_signal: bool = True
    baseline_alt_shift_V: Optional[float] = None
    baseline_alt_current_rel_change: Optional[float] = None
    smoothing_stable: Optional[bool] = None
    background_ratio: Optional[float] = None
    flags: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return clean(asdict(self))


@dataclass
class PairCandidate:
    sample_id: str
    pair_id: str
    ox_id: str
    red_id: str
    cycle_id: Optional[int]
    E_pa_V: float
    E_pc_V: float
    delta_Ep_V: float
    midpoint_V: float
    conventional: bool
    scores: dict                       # feature -> score in [0,1] or None
    available: dict                    # feature -> bool
    missing_reasons: dict              # feature -> reason
    current_ratio: Optional[float]
    L: Optional[float]
    q: float
    L_eff: Optional[float]
    unary: Optional[float]             # U = W_local * (L_eff - tau_pair)
    u_midpoint_V: Optional[float] = None
    u_separation_V: Optional[float] = None
    uncertainty_assumed: bool = False
    rank: Optional[int] = None
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        return clean(d)


@dataclass
class QCFlag:
    code: str
    severity: str
    reason: str
    threshold: Any = None
    candidate_ids: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return clean(asdict(self))


@dataclass
class LocalResult:
    """Output of :func:`analyze_cv` for one sample."""
    meta: SampleMeta
    ok: bool
    error: Optional[str] = None
    branches: list = field(default_factory=list)          # list[Branch]
    cycles: dict = field(default_factory=dict)            # cycle_key -> {"anodic": Branch|None, "cathodic": ...}
    primary_cycle: Optional[int] = None
    primary_cycle_rule: Optional[str] = None
    candidates: list = field(default_factory=list)        # list[PeakCandidate] (all cycles)
    pairs: list = field(default_factory=list)             # list[PairCandidate] (primary cycle)
    nonconventional_pairs: list = field(default_factory=list)
    pruned_pairs: int = 0
    local_best_id: str = NULL_STATE
    local_margin: Optional[float] = None
    sample_flags: list = field(default_factory=list)      # list[QCFlag] known before assignment
    ir_applied: bool = False
    ir_note: Optional[str] = None
    temperature_assumed: bool = True
    diagnostics: dict = field(default_factory=dict)
    trace: Optional[CVTrace] = None

    def primary_candidates(self, direction: Optional[str] = None) -> list:
        out = [c for c in self.candidates if c.cycle_id == self.primary_cycle]
        if direction:
            out = [c for c in out if c.branch == direction]
        return out

    def pair_by_id(self, pid: str) -> Optional[PairCandidate]:
        for p in self.pairs:
            if p.pair_id == pid:
                return p
        return None

    def candidate_by_id(self, cid: str) -> Optional[PeakCandidate]:
        for c in self.candidates:
            if c.candidate_id == cid:
                return c
        return None
