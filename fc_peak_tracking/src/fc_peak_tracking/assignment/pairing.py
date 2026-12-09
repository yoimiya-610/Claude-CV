"""Candidate space C_k = O_k x R_k and pair construction (spec 8.1, 8.7)."""
from __future__ import annotations

from ..models import PairCandidate
from .scoring import pair_score


def build_pairs(ox_cands, red_cands, branches: dict, cfg, sample_id: str,
                cycle_id: int | None) -> tuple[list[PairCandidate], list[PairCandidate], int]:
    """All oxidation/reduction combinations of one cycle.

    Conventional Fc pairing requires E_pa > E_pc; the other combinations are
    kept as ``nonconventional`` records (they document *why* nothing was
    accepted) but are never scored as Fc.
    Returns (pairs, nonconventional, n_pruned).
    """
    pairs: list[PairCandidate] = []
    nonconv: list[PairCandidate] = []
    counter = 0
    for ox in ox_cands:
        for red in red_cands:
            counter += 1
            delta = float(ox.E_peak_V - red.E_peak_V)
            mid = float(0.5 * (ox.E_peak_V + red.E_peak_V))
            ob = branches.get(ox.branch_id)
            rb = branches.get(red.branch_id)
            feat = pair_score(ox, red, ob, rb, cfg, None)
            pc = PairCandidate(
                sample_id=sample_id,
                pair_id=f"{sample_id}-p{counter}",
                ox_id=ox.candidate_id,
                red_id=red.candidate_id,
                cycle_id=cycle_id,
                E_pa_V=float(ox.E_peak_V),
                E_pc_V=float(red.E_peak_V),
                delta_Ep_V=delta,
                midpoint_V=mid,
                conventional=bool(delta > 0),
                scores=feat["scores"],
                available=feat["available"],
                missing_reasons=feat["missing_reasons"],
                current_ratio=feat["ratio"],
                L=feat["L"],
                q=feat["q"],
                L_eff=feat["L_eff"],
                unary=feat["unary"],
                u_midpoint_V=feat["u_midpoint_V"],
                u_separation_V=feat["u_separation_V"],
                uncertainty_assumed=feat["uncertainty_assumed"],
            )
            if delta <= 0:
                pc.notes.append("E_pa <= E_pc: not a conventional reversible pair")
                nonconv.append(pc)
            else:
                pairs.append(pc)

    pairs.sort(key=lambda p: (-(p.L_eff if p.L_eff is not None else -1.0), p.pair_id))
    max_pairs = int(cfg.get("scoring.max_pairs_per_cycle"))
    pruned = 0
    if len(pairs) > max_pairs:
        pruned = len(pairs) - max_pairs
        pairs = pairs[:max_pairs]
    pairs.sort(key=lambda p: p.pair_id)
    for rank, p in enumerate(sorted(pairs, key=lambda q: -(q.L_eff if q.L_eff is not None else -1.0)), start=1):
        p.rank = rank
    return pairs, nonconv, pruned
