"""Quality-control flags (spec 10.3).

Every flag records its code, configured severity, the numeric trigger and the
candidate ids involved.  Severity decides whether automatic acceptance is
blocked; it never changes the numbers.
"""
from __future__ import annotations

from ..models import ANODIC, CATHODIC, QCFlag


def make(code: str, reason: str, cfg, threshold=None, ids=None) -> QCFlag:
    return QCFlag(code=code, severity=cfg.severity(code), reason=reason,
                  threshold=threshold, candidate_ids=list(ids or []))


def _add(flags: list, flag: QCFlag):
    if not any(f.code == flag.code for f in flags):
        flags.append(flag)
    else:
        for f in flags:
            if f.code == flag.code:
                for i in flag.candidate_ids:
                    if i not in f.candidate_ids:
                        f.candidate_ids.append(i)
                break


def trace_flags(local, cfg) -> list[QCFlag]:
    flags: list[QCFlag] = []
    meta = local.meta
    if meta.source_type == "pdf_vector":
        _add(flags, make("PDF_DIGITIZED",
                         "signal digitised from PDF vector geometry, not instrument data", cfg))
    if not local.ir_applied:
        _add(flags, make("IR_UNCORRECTED",
                         local.ir_note or "no reliable uncompensated resistance correction", cfg))
    ref = (meta.reference_id or "").strip().lower()
    if ref in ("", "unknown", "as_exported", "none"):
        _add(flags, make("REFERENCE_UNKNOWN",
                         f"potential reference not established (reference_id={meta.reference_id!r})", cfg))
    analysed = [b for b in local.branches
                if local.primary_cycle is None or b.cycle_key == local.primary_cycle]
    if any(not b.noise_reliable for b in analysed):
        basis = ", ".join(sorted({b.noise_basis or "none" for b in analysed if not b.noise_reliable}))
        _add(flags, make("NOISE_ESTIMATE_UNRELIABLE",
                         f"noise estimate unreliable ({basis}); automatic acceptance blocked", cfg,
                         ids=[b.branch_id for b in analysed if not b.noise_reliable]))
    if len({b.direction for b in analysed}) < 2:
        _add(flags, make("INCOMPLETE_CYCLE", "no complete oxidation/reduction sweep pair found", cfg))
    dirs = {b.direction: b for b in analysed}
    for direction, code in ((ANODIC, "MISSING_OXIDATION_PEAK"), (CATHODIC, "MISSING_REDUCTION_PEAK")):
        if direction not in dirs:
            _add(flags, make(code, f"no {direction} branch in the analysed cycle", cfg))
    return flags


def candidate_flags(cands: list, cfg, direction: str) -> list[QCFlag]:
    flags: list[QCFlag] = []
    low = float(cfg.get("quality_control.low_snr_threshold"))
    strong = [c for c in cands if c.snr is not None and c.snr >= low]
    if not strong:
        strong = [c for c in cands if c.snr is not None]
    if len(strong) > 1:
        code = "MULTIPLE_OXIDATION_PEAKS" if direction == ANODIC else "MULTIPLE_REDUCTION_PEAKS"
        _add(flags, make(code, f"{len(strong)} competing {direction} candidates", cfg,
                         ids=[c.candidate_id for c in strong]))
    if not cands:
        code = "MISSING_OXIDATION_PEAK" if direction == ANODIC else "MISSING_REDUCTION_PEAK"
        _add(flags, make(code, f"no {direction} candidate detected", cfg))
    return flags


def selected_candidate_flags(cands: list, cfg) -> list[QCFlag]:
    """Flags that depend on a particular (selected) peak."""
    flags: list[QCFlag] = []
    low = float(cfg.get("quality_control.low_snr_threshold"))
    for c in cands:
        if "EDGE_TRUNCATED" in c.flags:
            _add(flags, make("EDGE_TRUNCATED",
                             f"peak at {c.E_peak_V:.3f} V lies near a scan boundary; the window may truncate it",
                             cfg, ids=[c.candidate_id]))
        if c.snr is not None and c.snr < low:
            _add(flags, make("LOW_SNR", f"peak {c.candidate_id} SNR {c.snr:.1f} < {low:g}", cfg,
                             threshold=low, ids=[c.candidate_id]))
    return flags
