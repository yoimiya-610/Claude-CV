import math
import unittest

from fc_peak_tracking.assignment.scoring import (combine_local, prominence_score, ratio_score,
                                                 separation_score)
from tests.helpers import cfg


class FeatureScoreTests(unittest.TestCase):
    def setUp(self):
        self.cfg = cfg()

    def test_separation_peaks_at_expected_value(self):
        mu = self.cfg.volts("physical_constraints.peak_separation.expected_mV")
        sigma = self.cfg.volts("physical_constraints.peak_separation.tolerance_mV")
        self.assertAlmostEqual(separation_score(mu, self.cfg), 1.0)
        self.assertAlmostEqual(separation_score(mu + sigma, self.cfg), math.exp(-0.5), places=9)
        self.assertLess(separation_score(0.30, self.cfg), 0.06)

    def test_ratio_score_is_symmetric_in_log(self):
        a = ratio_score(2.0, self.cfg)
        b = ratio_score(0.5, self.cfg)
        self.assertAlmostEqual(a, b, places=12)
        self.assertAlmostEqual(ratio_score(1.0, self.cfg), 1.0)
        self.assertEqual(ratio_score(0.0, self.cfg), 0.0)
        self.assertEqual(ratio_score(float("nan"), self.cfg), 0.0)

    def test_prominence_saturates(self):
        noise = 1e-9
        p0 = float(self.cfg.get("peak_detection.prominence_saturation_snr")) * noise
        self.assertAlmostEqual(prominence_score(p0, noise, self.cfg), 1 - math.exp(-1), places=9)
        self.assertAlmostEqual(prominence_score(3 * p0, noise, self.cfg), 1 - math.exp(-3), places=9)
        self.assertEqual(prominence_score(1e-9, None, self.cfg), 0.0)

    def test_combine_renormalises_available_features(self):
        scores = {"peak_separation": 0.8, "current_ratio": 0.4, "peak_shape": 0.6, "prominence": 1.0}
        avail = {k: True for k in scores}
        L, q, L_eff = combine_local(scores, avail, self.cfg)
        w = self.cfg.local_weights
        expected = sum(w[k] * scores[k] for k in scores) / sum(w.values())
        self.assertAlmostEqual(L, expected, places=12)
        self.assertAlmostEqual(q, 1.0)
        self.assertAlmostEqual(L_eff, L)

    def test_missing_feature_lowers_coverage(self):
        scores = {"peak_separation": 0.9, "current_ratio": None, "peak_shape": 0.9, "prominence": 0.9}
        avail = {"peak_separation": True, "current_ratio": False, "peak_shape": True, "prominence": True}
        L, q, L_eff = combine_local(scores, avail, self.cfg)
        self.assertAlmostEqual(q, 0.55 / 0.75, places=12)
        self.assertAlmostEqual(L_eff, L * q, places=12)

    def test_removing_bad_feature_cannot_raise_effective_score(self):
        good = {"peak_separation": 0.9, "current_ratio": 0.05, "peak_shape": 0.9, "prominence": 0.9}
        full = {k: True for k in good}
        _, _, eff_full = combine_local(good, full, self.cfg)
        partial = dict(good)
        avail = dict(full, current_ratio=False)
        _, _, eff_partial = combine_local(partial, avail, self.cfg)
        self.assertLessEqual(eff_partial, eff_full + 1e-12)

    def test_no_available_feature_gives_no_score(self):
        L, q, L_eff = combine_local({}, {}, self.cfg)
        self.assertIsNone(L)
        self.assertEqual(q, 0.0)
        self.assertIsNone(L_eff)


if __name__ == "__main__":
    unittest.main()
