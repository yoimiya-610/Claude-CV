import tempfile
import unittest
from pathlib import Path

from fc_peak_tracking.config import ConfigError, load_config


class ConfigTests(unittest.TestCase):
    def test_defaults_load_and_convert_mV(self):
        cfg = load_config()
        self.assertAlmostEqual(cfg.volts("preprocessing.smoothing.window_mV"), 0.015)
        self.assertAlmostEqual(cfg.volts("physical_constraints.peak_separation.expected_mV"), 0.080)
        self.assertEqual(cfg.local_weight_total, 0.75)

    def test_null_prominence_is_not_zero(self):
        cfg = load_config()
        self.assertIsNone(cfg.get("peak_detection.min_prominence_A"))
        self.assertIsNone(cfg.get("preprocessing.noise.noise_floor_A"))

    def test_unknown_key_rejected(self):
        with self.assertRaises(ConfigError):
            load_config(None, ["scoring.peak_separation_typo=0.3"])

    def test_bad_enum_rejected(self):
        with self.assertRaises(ConfigError):
            load_config(None, ["preprocessing.baseline.method=magic"])

    def test_range_violation_rejected(self):
        with self.assertRaises(ConfigError):
            load_config(None, ["quality_control.min_evidence_coverage=1.5"])

    def test_null_not_allowed_for_non_nullable(self):
        with self.assertRaises(ConfigError):
            load_config(None, ["scoring.peak_separation=null"])

    def test_hardcoded_monotonicity_refused(self):
        with self.assertRaises(ConfigError):
            load_config(None, ["global_optimization.enforce_monotonicity=true"])

    def test_user_file_merges(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "c.yaml"
            p.write_text("scoring:\n  peak_separation: 0.4\n", encoding="utf-8")
            cfg = load_config(p)
            self.assertEqual(cfg.get("scoring.peak_separation"), 0.4)
            self.assertEqual(cfg.get("scoring.current_ratio"), 0.20)

    def test_hash_is_stable_and_sensitive(self):
        a = load_config()
        b = load_config()
        c = load_config(None, ["scoring.peak_separation=0.31"])
        self.assertEqual(a.hash, b.hash)
        self.assertNotEqual(a.hash, c.hash)

    def test_parameter_status_is_heuristic(self):
        cfg = load_config()
        self.assertEqual(cfg.parameter_status("scoring.peak_separation"), "initial_heuristic_unvalidated")
        prov = cfg.provenance()
        self.assertEqual(prov["validated_parameters"], [])

    def test_volts_rejects_non_potential_key(self):
        with self.assertRaises(ConfigError):
            load_config().volts("scoring.peak_separation")


if __name__ == "__main__":
    unittest.main()
