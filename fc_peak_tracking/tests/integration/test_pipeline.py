"""End-to-end behaviour on synthetic CVs (spec 14.2 scenario table)."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from fc_peak_tracking.assignment.confidence import finalize_assignment
from fc_peak_tracking.batch import run_batch
from fc_peak_tracking.models import STATUS_ACCEPTED, STATUS_ERROR, STATUS_REJECTED, STATUS_REVIEW, \
    STATUS_SINGLE
from fc_peak_tracking.simulation import RedoxSystem
from fc_peak_tracking.synthetic import SynthSpec, build_trace, family
from fc_peak_tracking.workflow import analyze_cv, track_family
from tests.helpers import cfg


def local_of(spec: SynthSpec, config=None):
    trace, truth = build_trace(spec)
    return analyze_cv(trace, config or cfg()), truth, trace


class ReversiblePeakTests(unittest.TestCase):
    def setUp(self):
        self.cfg = cfg()

    def test_reversible_pair_accepted(self):
        local, truth, _ = local_of(SynthSpec(sample_id="R1", E0_V=3.15, seed=3), self.cfg)
        self.assertTrue(local.ok, local.error)
        rec = finalize_assignment(local, None, self.cfg)
        self.assertEqual(rec["assignment_status"], STATUS_ACCEPTED)
        self.assertAlmostEqual(rec["E_pa_V"], truth["E_pa_V"], delta=0.005)
        self.assertAlmostEqual(rec["E_pc_V"], truth["E_pc_V"], delta=0.005)
        self.assertAlmostEqual(rec["delta_Ep_V"], 0.057, delta=0.012)
        self.assertTrue(rec["calibration_eligible"])
        self.assertIsNotNone(rec["E_half_V"])
        self.assertAlmostEqual(rec["E_half_V"], 0.5 * (truth["E_pa_V"] + truth["E_pc_V"]), delta=0.005)

    def test_score_is_not_reported_as_probability(self):
        local, _, _ = local_of(SynthSpec(sample_id="R2", seed=4), self.cfg)
        rec = finalize_assignment(local, None, self.cfg)
        sel = rec["selected_candidate"]
        self.assertIn("heuristic_score", sel)
        self.assertIn("effective_score", sel)
        self.assertIn("evidence_coverage", sel)
        self.assertNotIn("probability", sel.keys())
        self.assertNotIn("confidence_score", rec)

    def test_global_potential_shift(self):
        a, ta, _ = local_of(SynthSpec(sample_id="S1", E0_V=3.05, seed=5), self.cfg)
        b, tb, _ = local_of(SynthSpec(sample_id="S2", E0_V=3.25, seed=5,
                                      E_low_V=2.85, E_high_V=3.65), self.cfg)
        ra = finalize_assignment(a, None, self.cfg)
        rb = finalize_assignment(b, None, self.cfg)
        self.assertEqual(ra["assignment_status"], STATUS_ACCEPTED)
        self.assertEqual(rb["assignment_status"], STATUS_ACCEPTED)
        self.assertAlmostEqual(rb["E_half_V"] - ra["E_half_V"], 0.20, delta=0.006)

    def test_current_unit_conversion_is_equivalent(self):
        a, _, _ = local_of(SynthSpec(sample_id="U1", seed=6), self.cfg)
        b, _, _ = local_of(SynthSpec(sample_id="U2", seed=6, current_units="uA"), self.cfg)
        # the uA trace is only comparable after the explicit unit conversion at load time
        from fc_peak_tracking.models import CVTrace, SampleMeta
        trace, _ = build_trace(SynthSpec(sample_id="U3", seed=6, current_units="uA"))
        converted = CVTrace(meta=trace.meta, potential_V=trace.potential_V,
                            current_A=trace.current_A * 1e-6)
        c = analyze_cv(converted, self.cfg)
        pa = [p for p in a.pairs if p.pair_id == a.local_best_id][0]
        pc_ = [p for p in c.pairs if p.pair_id == c.local_best_id][0]
        self.assertAlmostEqual(pa.E_pa_V, pc_.E_pa_V, delta=0.001)
        self.assertAlmostEqual(pa.delta_Ep_V, pc_.delta_Ep_V, delta=0.002)
        self.assertAlmostEqual(pa.L_eff, pc_.L_eff, delta=0.02)
        self.assertNotEqual(b.meta.current_unit_known, False)

    def test_reference_unknown_blocks_calibration(self):
        local, _, _ = local_of(SynthSpec(sample_id="R3", seed=7, reference_id=None), self.cfg)
        rec = finalize_assignment(local, None, self.cfg)
        self.assertIn("REFERENCE_UNKNOWN", [f["code"] for f in rec["qc_flags"]])
        self.assertEqual(rec["assignment_status"], STATUS_ACCEPTED)
        self.assertFalse(rec["calibration_eligible"])
        self.assertIsNone(rec["E_half_V"])
        self.assertIsNotNone(rec["candidate_midpoint_V"])


class NegativeCaseTests(unittest.TestCase):
    def setUp(self):
        self.cfg = cfg()

    def test_no_analyte_is_rejected(self):
        spec = SynthSpec(sample_id="N1", seed=8, concentration_mol_cm3=0.0, noise_A=1e-8,
                         bg_slope_A_per_V=2e-7)
        local, _, _ = local_of(spec, self.cfg)
        rec = finalize_assignment(local, None, self.cfg)
        self.assertIn(rec["assignment_status"], (STATUS_REJECTED, STATUS_SINGLE, STATUS_REVIEW))
        self.assertIsNone(rec["E_half_V"])
        self.assertFalse(rec["calibration_eligible"])

    def test_monotonic_curve_no_candidates(self):
        E = np.linspace(2.8, 3.6, 801)
        I = 1e-6 * (E - 2.8) + np.random.default_rng(0).normal(0, 5e-9, E.size)
        from tests.helpers import raw_trace
        local = analyze_cv(raw_trace(E, I), self.cfg)
        self.assertEqual(local.pairs, [])
        rec = finalize_assignment(local, None, self.cfg)
        self.assertEqual(rec["assignment_status"], STATUS_REJECTED)
        self.assertIsNone(rec["candidate_midpoint_V"])

    def test_strong_background_does_not_create_peak(self):
        spec = SynthSpec(sample_id="BG", seed=9, concentration_mol_cm3=0.0,
                         bg_slope_A_per_V=5e-5, capacitive_A=1e-6, noise_A=2e-8)
        local, _, _ = local_of(spec, self.cfg)
        rec = finalize_assignment(local, None, self.cfg)
        self.assertNotEqual(rec["assignment_status"], STATUS_ACCEPTED)
        self.assertIsNone(rec["E_half_V"])

    def test_irreversible_single_peak(self):
        spec = SynthSpec(sample_id="IRR", seed=10, E0_V=3.30, k0_cm_s=3e-6, E_high_V=3.75)
        local, _, _ = local_of(spec, self.cfg)
        rec = finalize_assignment(local, None, self.cfg)
        self.assertIn(rec["assignment_status"], (STATUS_SINGLE, STATUS_REVIEW, STATUS_REJECTED))
        self.assertIsNone(rec["E_half_V"])

    def test_large_separation_goes_to_review(self):
        spec = SynthSpec(sample_id="SLOW", seed=11, E0_V=3.2, k0_cm_s=2e-4)
        local, _, _ = local_of(spec, self.cfg)
        rec = finalize_assignment(local, None, self.cfg)
        self.assertEqual(rec["assignment_status"], STATUS_REVIEW)
        self.assertIn("LARGE_PEAK_SEPARATION", [f["code"] for f in rec["qc_flags"]])
        self.assertIsNone(rec["E_half_V"])


class CompetitionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = cfg()

    def test_extra_oxidation_peak_does_not_win(self):
        extra = RedoxSystem(E0_V=3.22, C_bulk_mol_cm3=6e-7, k0_cm_s=5e-5)
        spec = SynthSpec(sample_id="C1", E0_V=3.24, seed=12, extra_systems=[extra])
        local, truth, _ = local_of(spec, self.cfg)
        ox = local.primary_candidates("anodic")
        self.assertGreaterEqual(len(ox), 2, "both oxidation peaks must be retained")
        codes = [f.code for f in __import__("fc_peak_tracking.assignment.qc", fromlist=["x"])
                 .candidate_flags(ox, self.cfg, "anodic")]
        self.assertIn("MULTIPLE_OXIDATION_PEAKS", codes)
        rec = finalize_assignment(local, None, self.cfg)
        self.assertEqual(rec["assignment_status"], STATUS_ACCEPTED)
        self.assertAlmostEqual(rec["E_pa_V"], truth["E_pa_V"], delta=0.012)
        self.assertLess(rec["delta_Ep_V"], 0.15, "the condensed non-Fc peak must not be paired as Fc")
        self.assertTrue(rec["alternatives"], "the competing pair must remain visible")


class IRCorrectionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = cfg()

    def test_ohmic_drop_widens_and_correction_narrows(self):
        base = dict(sample_id="RU", seed=13, E0_V=3.2)
        clean, tc, _ = local_of(SynthSpec(**base), self.cfg)
        trace_ru, _ = build_trace(SynthSpec(**base, Ru_ohm=20000.0))
        observed = analyze_cv(trace_ru, cfg(**{"preprocessing|ir_correction": "none"}))
        rec_obs = finalize_assignment(observed, None, cfg(**{"preprocessing|ir_correction": "none"}))
        corrected = analyze_cv(trace_ru, cfg(**{"preprocessing|ir_correction": "metadata_only"}))
        self.assertTrue(corrected.ir_applied)
        rec = finalize_assignment(corrected, None, cfg(**{"preprocessing|ir_correction": "metadata_only"}))
        d_clean = tc["E_pa_V"] - tc["E_pc_V"]
        self.assertGreater(rec_obs["delta_Ep_V"], d_clean + 0.15, "ohmic drop must widen the raw separation")
        self.assertLess(rec["delta_Ep_V"], rec_obs["delta_Ep_V"] - 0.10)
        # exact recovery is not expected: Ru also distorts the effective sweep (spec 4.1)
        self.assertLess(abs(rec["delta_Ep_V"] - d_clean), 0.06)

    def test_full_compensation_is_not_applied_twice(self):
        trace, _ = build_trace(SynthSpec(sample_id="RU2", seed=14, Ru_ohm=20000.0))
        trace.meta.ru_compensated_fraction = 1.0
        local = analyze_cv(trace, cfg(**{"preprocessing|ir_correction": "metadata_only"}))
        self.assertFalse(local.ir_applied)
        self.assertIn("compensated fraction", (local.ir_note or ""))

    def test_disabled_correction_keeps_raw(self):
        trace, _ = build_trace(SynthSpec(sample_id="RU3", seed=15, Ru_ohm=20000.0))
        local = analyze_cv(trace, cfg(**{"preprocessing|ir_correction": "none"}))
        self.assertFalse(local.ir_applied)
        self.assertTrue(np.allclose(local.branches[0].E, trace.potential_V[
            local.branches[0].raw_indices]))


class FamilyTests(unittest.TestCase):
    def setUp(self):
        self.cfg = cfg()

    def _run(self, specs):
        locals_, truths = [], []
        for sp in specs:
            tr, truth = build_trace(sp)
            locals_.append(analyze_cv(tr, self.cfg))
            truths.append(truth)
        fam = track_family(locals_, None, self.cfg)
        return locals_, fam, truths

    def test_trend_is_soft(self):
        xs = [0.0, 0.25, 0.5, 0.75]
        specs = [SynthSpec(sample_id=f"T{i}", family_id="F", composition_x=x,
                           E0_V=3.10 + 0.10 * x, seed=20 + i) for i, x in enumerate(xs)]
        locals_, fam, truths = self._run(specs)
        self.assertTrue(fam.tracked)
        for local in locals_:
            self.assertEqual(fam.global_selection[local.meta.sample_id], local.local_best_id)

    def test_non_monotonic_trend_not_forced(self):
        trend = {0.0: 3.10, 0.25: 3.28, 0.5: 3.12, 0.75: 3.30}
        specs = [SynthSpec(sample_id=f"M{i}", family_id="F2", composition_x=x, E0_V=trend[x],
                           seed=30 + i) for i, x in enumerate(trend)]
        locals_, fam, truths = self._run(specs)
        for (local, truth) in zip(locals_, truths):
            rec = finalize_assignment(local, fam, self.cfg)
            self.assertEqual(rec["assignment_status"], STATUS_ACCEPTED)
            self.assertAlmostEqual(rec["E_pa_V"], truth["E_pa_V"], delta=0.01)

    def test_gap_is_not_interpolated(self):
        specs = [
            SynthSpec(sample_id="G0", family_id="F3", composition_x=0.0, E0_V=3.12, seed=40),
            SynthSpec(sample_id="G1", family_id="F3", composition_x=0.5, concentration_mol_cm3=0.0,
                      noise_A=1e-8, seed=41),
            SynthSpec(sample_id="G2", family_id="F3", composition_x=1.0, E0_V=3.28, seed=42),
        ]
        locals_, fam, _ = self._run(specs)
        self.assertEqual(fam.global_selection["G1"], "NULL")
        rec = finalize_assignment(locals_[1], fam, self.cfg)
        self.assertIsNone(rec["E_pa_V"])
        self.assertIsNone(rec["candidate_midpoint_V"])

    def test_local_only_when_no_composition(self):
        specs = [SynthSpec(sample_id="L1", family_id="F4", seed=50),
                 SynthSpec(sample_id="L2", family_id="F4", seed=51)]
        locals_, fam, _ = self._run(specs)
        self.assertFalse(fam.tracked)
        rec = finalize_assignment(locals_[0], fam, self.cfg)
        self.assertIn("LOCAL_ONLY", [f["code"] for f in rec["qc_flags"]])
        self.assertEqual(rec["margin_type"], "local")


class BatchTests(unittest.TestCase):
    def _write_manifest(self, root: Path, n=3):
        rows = []
        for i in range(n):
            tr, _ = build_trace(SynthSpec(sample_id=f"B{i}", family_id="BF", composition_x=0.25 * i,
                                          E0_V=3.10 + 0.05 * i, seed=60 + i))
            pd.DataFrame({"potential_V": tr.potential_V, "current_A": tr.current_A}).to_csv(
                root / f"b{i}.csv", index=False)
            rows.append({"sample_id": f"B{i}", "family_id": "BF", "file": f"b{i}.csv",
                         "composition_x": 0.25 * i, "composition_basis": "molar",
                         "scan_rate_V_s": 0.005, "temperature_K": 298.15,
                         "reference_id": "test_ref"})
        man = {"defaults": {"units": {"potential": "V", "current": "A"},
                            "current_sign": "anodic_positive"},
               "samples": rows}
        path = root / "manifest.yaml"
        path.write_text(yaml.safe_dump(man, sort_keys=False), encoding="utf-8")
        return path

    def test_batch_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            man = self._write_manifest(root)
            res = run_batch(man, cfg(), root / "out", write_figures=True)
            self.assertEqual(res["n_samples"], 3)
            for name in ("summary.csv", "peak_candidates.csv", "pair_candidates.csv", "results.json",
                         "qc_report.json", "global_paths.json", "config_snapshot.yaml",
                         "processing_log.txt", "assignment_report.md", "anomaly_report.md"):
                self.assertTrue((root / "out" / name).exists(), name)
            figs = list((root / "out" / "figures").glob("*.png"))
            self.assertGreater(len(figs), 0)
            summary = pd.read_csv(root / "out" / "summary.csv")
            self.assertEqual(len(summary), 3)
            for col in ("E_pa_V", "E_pc_V", "E_half_V", "effective_score", "qc_flags"):
                self.assertIn(col, summary.columns)

    def test_broken_sample_is_isolated(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            man = self._write_manifest(root)
            (root / "bad.csv").write_text("potential_V,current_A\nfoo,bar\n1,2\n", encoding="utf-8")
            data = yaml.safe_load(man.read_text())
            data["samples"].append({"sample_id": "BAD", "family_id": "BF", "file": "bad.csv"})
            man.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
            res = run_batch(man, cfg(), root / "out", write_figures=False)
            self.assertEqual(res["n_samples"], 4)
            self.assertEqual(res["status_counts"].get("error"), 1)
            bad = [r for r in res["records"] if r["sample_id"] == "BAD"][0]
            self.assertEqual(bad["assignment_status"], "error")
            self.assertIsNone(bad["E_half_V"])
            self.assertTrue(bad["error"])

    def test_missing_file_is_reported(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data = {"defaults": {}, "samples": [{"sample_id": "X", "file": "nope.csv"}]}
            man = root / "m.yaml"
            man.write_text(yaml.safe_dump(data), encoding="utf-8")
            res = run_batch(man, cfg(), root / "out", write_figures=False)
            self.assertEqual(res["status_counts"].get("error"), 1)
            self.assertIn("not found", res["records"][0]["error"])

    def test_empty_manifest_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            man = root / "m.yaml"
            man.write_text(yaml.safe_dump({"samples": []}), encoding="utf-8")
            with self.assertRaises(Exception):
                run_batch(man, cfg(), root / "out", write_figures=False)

    def test_deterministic_repeat(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            man = self._write_manifest(root)
            a = run_batch(man, cfg(), root / "a", write_figures=False)
            b = run_batch(man, cfg(), root / "b", write_figures=False)
            ja = json.loads((root / "a" / "results.json").read_text())
            jb = json.loads((root / "b" / "results.json").read_text())
            for j in (ja, jb):
                j["provenance"].pop("generated_utc", None)
            self.assertEqual(ja, jb)


if __name__ == "__main__":
    unittest.main()
