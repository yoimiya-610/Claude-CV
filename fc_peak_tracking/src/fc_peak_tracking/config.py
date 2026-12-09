"""Configuration loading, validation, unit conversion and hashing.

The packaged ``data/default.yaml`` is the single schema: user files are deep-merged
on top of it, unknown keys are rejected (typo protection) and every value is
type/range checked.  All thresholds used by the algorithm are read through this
module; the core code contains no tuned literals.
"""
from __future__ import annotations

import copy
import hashlib
import json
from importlib import resources
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml


class ConfigError(ValueError):
    """Raised for invalid configuration files or values."""


_ENUMS: dict[str, set] = {
    "input.potential_unit": {"V", "mV"},
    "input.current_unit": {"A", "mA", "uA", "µA", "nA", "pA"},
    "input.current_sign": {"anodic_positive", "cathodic_positive"},
    "preprocessing.cycle_pairing": {"anodic_then_cathodic", "cathodic_then_anodic"},
    "preprocessing.cycle_selection": {"configured_or_all", "configured"},
    "preprocessing.primary_cycle_rule": {"first_complete", "last_complete", "configured"},
    "preprocessing.stitch_closed_loop": {"auto", "always", "never"},
    "preprocessing.ir_correction": {"none", "metadata_only"},
    "preprocessing.interpolation": {"linear", "pchip"},
    "preprocessing.smoothing.method": {"savitzky_golay"},
    "preprocessing.noise.method": {"robust_mad"},
    "preprocessing.noise.estimator": {"second_difference", "first_difference"},
    "preprocessing.baseline.method": {"adaptive", "asls", "masked_polynomial", "none"},
    "preprocessing.baseline.sensitivity.alt_method": {"stiffer_asls", "masked_polynomial", "none"},
    "physical_constraints.peak_shape.template": {"theoretical_reversible", "none"},
    "physical_constraints.peak_shape.similarity": {"cosine", "centered_cosine"},
    "scoring.missing_feature_policy": {"coverage_penalty"},
    "global_optimization.method": {"dynamic_programming"},
    "global_optimization.continuity_loss": {"huber"},
}

# (min, max) inclusive; None = unbounded
_RANGES: dict[str, tuple] = {
    "preprocessing.direction.vertex_min_prominence_mV": (1e-6, None),
    "preprocessing.direction.hold_threshold_mV": (0.0, None),
    "preprocessing.direction.min_hold_points": (1, None),
    "preprocessing.direction.min_branch_span_mV": (0.0, None),
    "preprocessing.direction.partial_branch_fraction": (0.0, 1.0),
    "preprocessing.stitch_tolerance_mV": (0.0, None),
    "preprocessing.potential_step_mV": (1e-3, None),
    "preprocessing.max_gap_mV": (1e-3, None),
    "preprocessing.smoothing.window_mV": (1e-3, None),
    "preprocessing.smoothing.polyorder": (1, 7),
    "preprocessing.smoothing.position_tolerance_mV": (0.0, None),
    "preprocessing.noise.min_points": (5, None),
    "preprocessing.noise.noise_floor_A": (0.0, None),
    "preprocessing.noise.diagnostic_relative_floor": (1e-12, 1.0),
    "preprocessing.baseline.asls.stiffness_window_mV": (1e-3, None),
    "preprocessing.baseline.asls.asymmetry": (1e-6, 0.5),
    "preprocessing.baseline.asls.iterations": (1, 1000),
    "preprocessing.baseline.masked_polynomial.degree": (0, 6),
    "preprocessing.baseline.masked_polynomial.mask_width_factor": (0.0, None),
    "preprocessing.baseline.masked_polynomial.iterations": (1, 100),
    "preprocessing.baseline.sensitivity.alt_stiffness_factor": (1.01, 100.0),
    "preprocessing.baseline.sensitivity.position_tolerance_mV": (0.0, None),
    "preprocessing.baseline.sensitivity.current_rel_tolerance": (0.0, None),
    "preprocessing.baseline.background_dominated_ratio": (0.0, None),
    "peak_detection.min_prominence_A": (0.0, None),
    "peak_detection.min_snr": (0.0, None),
    "peak_detection.min_width_mV": (0.0, None),
    "peak_detection.min_distance_mV": (0.0, None),
    "peak_detection.shoulder_min_snr": (0.0, None),
    "peak_detection.edge_exclusion_mV": (0.0, None),
    "peak_detection.edge_warning_factor": (1.0, 10.0),
    "peak_detection.prominence_saturation_snr": (1e-9, None),
    "peak_detection.raw_refine_half_window_mV": (0.0, None),
    "peak_detection.raw_match_tolerance_mV": (0.0, None),
    "peak_detection.uncertainty_fit_half_window_mV": (1e-3, None),
    "peak_detection.max_candidates_per_branch": (1, None),
    "physical_constraints.electron_number": (1, 10),
    "physical_constraints.temperature_K_default": (1.0, None),
    "physical_constraints.peak_separation.tolerance_mV": (1e-6, None),
    "physical_constraints.current_ratio.expected": (1e-9, None),
    "physical_constraints.current_ratio.log_sigma": (1e-9, None),
    "physical_constraints.current_ratio.min_residual_snr": (0.0, None),
    "physical_constraints.peak_shape.leading_window_mV": (1e-3, None),
    "physical_constraints.peak_shape.trailing_window_mV": (0.0, None),
    "physical_constraints.peak_shape.max_width_stretch": (1.0, 20.0),
    "physical_constraints.peak_shape.stretch_steps": (1, 1000),
    "physical_constraints.peak_shape.min_window_fraction": (0.0, 1.0),
    "scoring.peak_separation": (0.0, 1.0),
    "scoring.current_ratio": (0.0, 1.0),
    "scoring.peak_shape": (0.0, 1.0),
    "scoring.prominence": (0.0, 1.0),
    "scoring.composition_continuity": (0.0, None),
    "scoring.pair_acceptance_cost": (0.0, 1.0),
    "scoring.max_pairs_per_cycle": (1, None),
    "global_optimization.huber_delta": (1e-9, None),
    "global_optimization.half_wave_transition_weight": (0.0, 1.0),
    "global_optimization.transition_center": (0.0, 1.0),
    "global_optimization.midpoint_floor_mV": (1e-6, None),
    "global_optimization.midpoint_scale_mV_per_fraction": (0.0, None),
    "global_optimization.separation_floor_mV": (1e-6, None),
    "global_optimization.separation_scale_mV_per_fraction": (0.0, None),
    "global_optimization.unknown_peak_uncertainty_mV": (0.0, None),
    "global_optimization.outlier_z": (0.0, None),
    "global_optimization.tie_tolerance": (0.0, 1e-3),
    "quality_control.min_effective_score_for_acceptance": (0.0, 1.0),
    "quality_control.min_evidence_coverage": (0.0, 1.0),
    "quality_control.min_global_margin": (0.0, None),
    "quality_control.min_local_margin": (0.0, None),
    "quality_control.review_min_pair_score": (0.0, 1.0),
    "quality_control.competition_delta": (0.0, 1.0),
    "quality_control.low_snr_threshold": (0.0, None),
    "quality_control.overlap_distance_factor": (0.0, None),
    "quality_control.high_confidence.min_effective_score": (0.0, 1.0),
    "quality_control.high_confidence.min_margin": (0.0, None),
    "quality_control.medium_min_score": (0.0, 1.0),
    "quality_control.single_peak.min_snr": (0.0, None),
    "quality_control.single_peak.max_pair_separation_mV": (0.0, None),
    "output.max_alternatives": (0, None),
    "output.dpi": (30, 1200),
}

# keys whose default is null: allowed non-null types
_NULLABLE: dict[str, tuple] = {
    "preprocessing.selected_cycle": (int,),
    "preprocessing.noise.noise_floor_A": (int, float),
    "peak_detection.min_prominence_A": (int, float),
    "peak_detection.min_width_mV": (int, float),
    "peak_detection.min_distance_mV": (int, float),
    "peak_detection.absolute_search_window_V": (list,),
}

_SEVERITIES = {"info", "warning", "blocker"}
LOCAL_WEIGHT_KEYS = ("peak_separation", "current_ratio", "peak_shape", "prominence")


def _default_path() -> Path:
    return Path(str(resources.files("fc_peak_tracking") / "data" / "default.yaml"))


def _load_yaml(path: Path) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except FileNotFoundError as exc:
        raise ConfigError(f"configuration file not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"top level of {path} must be a mapping")
    return data


def _merge(base: dict, override: Mapping, prefix: str = "") -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        path = f"{prefix}{key}"
        if key not in base:
            # free-form maps whose keys are not fixed by the schema
            if prefix.rstrip(".") in ("parameter_status.validation_evidence",
                                      "quality_control.flag_severity"):
                out[key] = copy.deepcopy(value)
                continue
            raise ConfigError(f"unknown configuration key: {path}")
        if isinstance(base[key], dict) and isinstance(value, Mapping) and path not in (
                "parameter_status.validation_evidence",):
            out[key] = _merge(base[key], value, path + ".")
        else:
            out[key] = copy.deepcopy(value)
    return out


def _parse_override(text: str) -> tuple[list[str], Any]:
    if "=" not in text:
        raise ConfigError(f"override must look like a.b.c=value, got {text!r}")
    key, raw = text.split("=", 1)
    return key.strip().split("."), yaml.safe_load(raw)


def _walk(d: Mapping, prefix: str = ""):
    for k, v in d.items():
        p = f"{prefix}{k}"
        yield p, v
        if isinstance(v, Mapping):
            yield from _walk(v, p + ".")


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _validate(data: dict, defaults: dict) -> list[str]:
    errors: list[str] = []
    flat_default = dict(_walk(defaults))
    for path, value in _walk(data):
        if path.startswith("parameter_status.validation_evidence.") or \
                path.startswith("quality_control.flag_severity."):
            continue
        dv = flat_default.get(path, None)
        if path not in flat_default:
            errors.append(f"unknown key {path}")
            continue
        if value is None:
            if dv is not None and path not in _NULLABLE:
                errors.append(f"{path} may not be null")
            continue
        if dv is None:
            allowed = _NULLABLE.get(path)
            if allowed is None:
                errors.append(f"{path}: no type information for nullable key")
            elif not isinstance(value, allowed) or isinstance(value, bool):
                errors.append(f"{path}: expected {allowed} or null, got {type(value).__name__}")
            continue
        if isinstance(dv, bool):
            if not isinstance(value, bool):
                errors.append(f"{path}: expected bool, got {value!r}")
        elif _is_number(dv):
            if not _is_number(value):
                errors.append(f"{path}: expected number, got {value!r}")
            elif isinstance(dv, int) and not isinstance(dv, bool) and isinstance(value, float) \
                    and not float(value).is_integer() and path in _RANGES and isinstance(_RANGES[path][0], int):
                errors.append(f"{path}: expected integer, got {value!r}")
        elif isinstance(dv, str):
            if not isinstance(value, str):
                errors.append(f"{path}: expected string, got {value!r}")
        elif isinstance(dv, list):
            if not isinstance(value, list):
                errors.append(f"{path}: expected list, got {value!r}")
        elif isinstance(dv, dict):
            if not isinstance(value, dict):
                errors.append(f"{path}: expected mapping")
        if path in _ENUMS and value not in _ENUMS[path]:
            errors.append(f"{path}: {value!r} not in {sorted(_ENUMS[path])}")
        if path in _RANGES and _is_number(value):
            lo, hi = _RANGES[path]
            if lo is not None and value < lo:
                errors.append(f"{path}: {value} < minimum {lo}")
            if hi is not None and value > hi:
                errors.append(f"{path}: {value} > maximum {hi}")
    # structural / cross-field checks
    sev = data["quality_control"]["flag_severity"]
    for code, level in sev.items():
        if level not in _SEVERITIES:
            errors.append(f"quality_control.flag_severity.{code}: {level!r} not in {sorted(_SEVERITIES)}")
    for code in data["quality_control"]["calibration_blocking_flags"]:
        if code not in sev:
            errors.append(f"calibration_blocking_flags: unknown flag {code}")
    sc = data["scoring"]
    weights = [sc[k] for k in LOCAL_WEIGHT_KEYS]
    if all(_is_number(w) for w in weights) and sum(weights) <= 0:
        errors.append("scoring: local weights must have a positive sum")
    win = data["peak_detection"]["absolute_search_window_V"]
    if win is not None and (len(win) != 2 or not all(_is_number(x) for x in win) or win[0] >= win[1]):
        errors.append("peak_detection.absolute_search_window_V must be null or [low, high] with low < high")
    sw = data["preprocessing"]["smoothing"]["sensitivity_windows_mV"]
    if not all(_is_number(x) and x > 0 for x in sw):
        errors.append("preprocessing.smoothing.sensitivity_windows_mV must contain positive numbers")
    lams = data["global_optimization"]["stability_lambdas"]
    if not all(_is_number(x) and x >= 0 for x in lams):
        errors.append("global_optimization.stability_lambdas must contain non-negative numbers")
    go = data["global_optimization"]
    if go["enforce_monotonicity"] or go["enforce_linearity"]:
        errors.append("enforce_monotonicity / enforce_linearity are not supported: continuity is a soft "
                      "constraint by design (spec 4.4, 9.5)")
    if go["connect_across_missing"]:
        errors.append("connect_across_missing=true is not implemented in v0.1 (spec 9.3)")
    if data["preprocessing"]["primary_cycle_rule"] == "configured" and \
            data["preprocessing"]["selected_cycle"] is None:
        errors.append("primary_cycle_rule=configured requires preprocessing.selected_cycle")
    return errors


class Config:
    """Validated, read-only view over the merged configuration."""

    def __init__(self, data: dict, sources: list[str], overrides: list[str]):
        self._data = data
        self.sources = sources
        self.overrides = overrides

    # -- access ---------------------------------------------------------
    def get(self, path: str) -> Any:
        node: Any = self._data
        for part in path.split("."):
            if not isinstance(node, Mapping) or part not in node:
                raise KeyError(f"configuration key not found: {path}")
            node = node[part]
        return copy.deepcopy(node) if isinstance(node, (dict, list)) else node

    def volts(self, path: str) -> float | None:
        """Return a potential parameter in V (``*_mV`` keys are converted)."""
        value = self.get(path)
        if value is None:
            return None
        if path.endswith("_mV") or path.endswith("_mV_per_fraction"):
            return float(value) / 1000.0
        if path.endswith("_V") or path.endswith("_V_per_fraction"):
            return float(value)
        raise ConfigError(f"{path} is not a potential parameter (_mV/_V suffix expected)")

    def severity(self, flag: str) -> str:
        return self._data["quality_control"]["flag_severity"].get(flag, "warning")

    @property
    def local_weights(self) -> dict[str, float]:
        return {k: float(self._data["scoring"][k]) for k in LOCAL_WEIGHT_KEYS}

    @property
    def local_weight_total(self) -> float:
        return sum(self.local_weights.values())

    @property
    def data(self) -> dict:
        return copy.deepcopy(self._data)

    # -- provenance -----------------------------------------------------
    def to_yaml(self) -> str:
        return yaml.safe_dump(self._data, sort_keys=False, allow_unicode=True)

    @property
    def hash(self) -> str:
        blob = json.dumps(self._data, sort_keys=True, ensure_ascii=True, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def parameter_status(self, path: str) -> str:
        validated = self._data["parameter_status"]["validated"] or []
        if path in validated:
            return "validated"
        return self._data["parameter_status"]["default"]

    def provenance(self) -> dict:
        return {
            "config_hash": self.hash,
            "sources": list(self.sources),
            "overrides": list(self.overrides),
            "algorithm_version": self._data["algorithm"]["version"],
            "parameter_status_default": self._data["parameter_status"]["default"],
            "validated_parameters": list(self._data["parameter_status"]["validated"] or []),
        }


def load_config(path: str | Path | None = None, overrides: Iterable[str] | None = None) -> Config:
    """Load defaults, merge an optional user YAML and ``a.b=value`` overrides, validate."""
    defaults = _load_yaml(_default_path())
    data = copy.deepcopy(defaults)
    sources = [f"package:{_default_path().name}"]
    if path is not None:
        user = _load_yaml(Path(path))
        data = _merge(data, user)
        sources.append(str(path))
    ov_list = list(overrides or [])
    for item in ov_list:
        keys, value = _parse_override(item)
        node = data
        for k in keys[:-1]:
            if not isinstance(node, dict) or k not in node:
                raise ConfigError(f"unknown configuration key in override: {item}")
            node = node[k]
        if keys[-1] not in node and ".".join(keys[:-1]) not in ("quality_control.flag_severity",):
            raise ConfigError(f"unknown configuration key in override: {item}")
        node[keys[-1]] = value
    errors = _validate(data, defaults)
    if errors:
        raise ConfigError("invalid configuration:\n  - " + "\n  - ".join(errors))
    return Config(data, sources, ov_list)
