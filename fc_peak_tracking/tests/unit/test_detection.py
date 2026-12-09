import unittest

import numpy as np

from fc_peak_tracking.workflow import analyze_cv
from tests.helpers import add_noise, cfg, gaussian_peak, raw_trace, triangular_program


def two_peak_trace(noise=5e-9, seed=0, height2=3e-7):
    E = triangular_program(2.8, 3.6, 400)
    half = E.size // 2
    I = np.zeros_like(E)
    up = E[:half + 1]
    I[:half + 1] = (gaussian_peak(up, 3.10, 6e-6, 0.025)
                    + gaussian_peak(up, 3.30, height2, 0.025))
    down = E[half:]
    I[half:] = -gaussian_peak(down, 3.05, 5e-6, 0.025)
    return raw_trace(E, add_noise(I, noise, seed), scan_rate_V_s=0.005)


class DetectionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = cfg()

    def test_two_anodic_one_cathodic(self):
        local = analyze_cv(two_peak_trace(), self.cfg)
        ox = local.primary_candidates("anodic")
        red = local.primary_candidates("cathodic")
        self.assertEqual(len(ox), 2)
        self.assertEqual(len(red), 1)
        self.assertAlmostEqual(ox[0].E_peak_V, 3.10, delta=0.01)
        self.assertAlmostEqual(ox[1].E_peak_V, 3.30, delta=0.01)
        self.assertAlmostEqual(red[0].E_peak_V, 3.05, delta=0.01)

    def test_low_prominence_peak_not_reported(self):
        local = analyze_cv(two_peak_trace(height2=1e-9), self.cfg)
        ox = local.primary_candidates("anodic")
        self.assertEqual(len(ox), 1)
        self.assertAlmostEqual(ox[0].E_peak_V, 3.10, delta=0.01)

    def test_monotonic_ramp_gives_no_candidates(self):
        E = triangular_program(2.8, 3.6, 300)
        I = 2e-7 * (E - E.min()) + 3e-7 * np.sign(np.diff(np.concatenate([[E[0]], E])))
        local = analyze_cv(raw_trace(E, add_noise(I, 5e-9)), self.cfg)
        self.assertEqual(local.primary_candidates("anodic"), [])
        self.assertEqual(local.primary_candidates("cathodic"), [])

    def test_candidate_features_are_populated(self):
        local = analyze_cv(two_peak_trace(), self.cfg)
        c = local.primary_candidates("anodic")[0]
        self.assertIsNotNone(c.raw_index)
        self.assertIsNotNone(c.raw_E_V)
        self.assertIsNotNone(c.I_res_A)
        self.assertGreater(c.snr, 3.0)
        self.assertGreater(c.width_V, 0.0)
        self.assertIsNotNone(c.Q_C)
        self.assertIsNotNone(c.shape_score)
        self.assertLessEqual(c.shape_score, 1.0)
        self.assertNotIn("EDGE_TRUNCATED", c.flags)

    def test_edge_peak_is_flagged_not_lost(self):
        E = triangular_program(2.8, 3.6, 400)
        half = E.size // 2
        I = np.zeros_like(E)
        up = E[:half + 1]
        I[:half + 1] = gaussian_peak(up, 3.575, 6e-6, 0.012)
        local = analyze_cv(raw_trace(E, add_noise(I, 5e-9)), self.cfg)
        ox = local.primary_candidates("anodic")
        self.assertTrue(ox, "a peak near the vertex must still be reported")
        self.assertIn("EDGE_TRUNCATED", ox[0].flags)

    def test_noise_scale_sets_threshold(self):
        quiet = analyze_cv(two_peak_trace(noise=1e-10, height2=1e-9, seed=1), self.cfg)
        noisy = analyze_cv(two_peak_trace(noise=5e-8, height2=1e-9, seed=1), self.cfg)
        self.assertEqual(len(noisy.primary_candidates("anodic")), 1)
        self.assertGreaterEqual(len(quiet.primary_candidates("anodic")), 1)

    def test_missing_noise_floor_blocks_confidence(self):
        E = triangular_program(2.8, 3.6, 50)   # too short for a noise estimate
        I = gaussian_peak(E, 3.1, 6e-6, 0.03)
        local = analyze_cv(raw_trace(E, I), cfg(**{"preprocessing|noise|min_points": 200}))
        self.assertFalse(local.branches[0].noise_reliable)
        codes = [f.code for f in local.sample_flags]
        self.assertIn("NOISE_ESTIMATE_UNRELIABLE", codes)


if __name__ == "__main__":
    unittest.main()


class EdgeTruncationTests(unittest.TestCase):
    """The truncation test must be local to the peak's own half-height contour.

    Regression: a strong background slope used to raise the residual at the crop
    boundary above the half-prominence level of an unrelated mid-window peak and
    mark *every* peak in the branch as EDGE_TRUNCATED.
    """

    def setUp(self):
        self.cfg = cfg()

    def test_mid_window_peak_is_not_truncated_on_steep_background(self):
        E = triangular_program(2.8, 3.6, 400)
        half = E.size // 2
        up = E[:half + 1]
        # large capacitive/background ramp plus a clean peak in the middle
        I = np.zeros_like(E)
        I[:half + 1] = gaussian_peak(up, 3.15, 2e-5, 0.03, baseline=0.0, slope=2e-4)
        I[half:] = gaussian_peak(E[half:], 3.10, -2e-5, 0.03, slope=-2e-4)
        local = analyze_cv(raw_trace(E, add_noise(I, 2e-9, 3)), self.cfg)
        ox = local.primary_candidates("anodic")
        target = [c for c in ox if abs(c.E_peak_V - 3.15) < 0.02]
        self.assertEqual(len(target), 1)
        self.assertNotIn("EDGE_TRUNCATED", target[0].flags)

    def test_peak_cut_by_the_turning_point_crop_is_truncated(self):
        E = triangular_program(2.8, 3.6, 400)
        half = E.size // 2
        I = np.zeros_like(E)
        # peak close enough to the switching potential that its half-height
        # contour is cut by the turning-point exclusion crop
        I[:half + 1] = gaussian_peak(E[:half + 1], 3.575, 8e-6, 0.03)
        I[half:] = -gaussian_peak(E[half:], 3.575, 8e-6, 0.03)
        local = analyze_cv(raw_trace(E, add_noise(I, 2e-9, 4)), self.cfg)
        flags = [f for c in local.candidates for f in c.flags]
        self.assertIn("EDGE_TRUNCATED", flags)
