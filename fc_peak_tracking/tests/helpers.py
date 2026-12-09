"""Shared helpers for the test suite."""
from __future__ import annotations

import numpy as np

from fc_peak_tracking.config import load_config
from fc_peak_tracking.models import CVTrace, SampleMeta

TWO_PI = 2 * np.pi


def cfg(**overrides):
    """Default configuration with optional ``a.b.c=value`` dotted overrides."""
    return load_config(None, [f"{k.replace('|', '.')}={v}" for k, v in overrides.items()])


def raw_trace(E, I, sample_id="T1", **meta_kwargs) -> CVTrace:
    meta = SampleMeta(sample_id=sample_id, reference_id=meta_kwargs.pop("reference_id", "test_ref"),
                      scan_rate_V_s=meta_kwargs.pop("scan_rate_V_s", 0.005),
                      temperature_K=meta_kwargs.pop("temperature_K", 298.15), **meta_kwargs)
    return CVTrace(meta=meta, potential_V=np.asarray(E, float), current_A=np.asarray(I, float))


def gaussian_peak(E, E0, height, sigma, baseline=0.0, slope=0.0):
    return baseline + slope * (E - E.min()) + height * np.exp(-0.5 * ((E - E0) / sigma) ** 2)


def triangular_program(lo, hi, n_half, cycles=1, start_low=True):
    parts = []
    for _ in range(cycles):
        a = np.linspace(lo, hi, n_half)
        b = np.linspace(hi, lo, n_half)
        parts.append(np.concatenate([a, b]) if start_low else np.concatenate([b, a]))
    return np.concatenate(parts)


def add_noise(I, sigma, seed=0):
    return I + np.random.default_rng(seed).normal(0, sigma, np.size(I))
