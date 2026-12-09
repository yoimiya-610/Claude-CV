import unittest

import numpy as np

from fc_peak_tracking.numerics import (asymmetric_least_squares, centered_cosine, contiguous_runs,
                                       find_peaks, huber, mad_sigma, pchip_interp, savgol_filter,
                                       trapezoid)


class SavgolTests(unittest.TestCase):
    def test_smoothing_reduces_noise_and_keeps_peak(self):
        x = np.linspace(0, 1, 401)
        clean = np.exp(-0.5 * ((x - 0.5) / 0.02) ** 2)
        noisy = clean + np.random.default_rng(0).normal(0, 0.01, x.size)
        sm = savgol_filter(noisy, 15, 3)
        self.assertLess(np.std(sm - clean), np.std(noisy - clean))
        self.assertLess(abs(np.argmax(sm) - np.argmax(clean)), 3)

    def test_nan_points_preserved(self):
        y = np.arange(50.0)
        y[20] = np.nan
        out = savgol_filter(y, 7, 2)
        self.assertTrue(np.isnan(out[20]))
        self.assertFalse(np.isnan(out[10]))

    def test_short_signal_passthrough(self):
        y = np.array([1.0, 2.0])
        np.testing.assert_allclose(savgol_filter(y, 15, 3), y)


class FindPeaksTests(unittest.TestCase):
    def setUp(self):
        self.x = np.linspace(0, 1, 1001)
        self.y = (np.exp(-0.5 * ((self.x - 0.3) / 0.02) ** 2)
                  + 0.5 * np.exp(-0.5 * ((self.x - 0.7) / 0.02) ** 2))

    def test_two_peaks_positions_and_prominence(self):
        r = find_peaks(self.y, prominence=0.1)
        self.assertEqual(list(r["peaks"]), [300, 700])
        self.assertAlmostEqual(r["prominences"][0], 1.0, places=3)
        self.assertAlmostEqual(r["prominences"][1], 0.5, places=3)

    def test_width_at_half_height(self):
        r = find_peaks(self.y, prominence=0.1)
        fwhm_expected = 2.3548 * 0.02 * 1000  # points
        self.assertAlmostEqual(r["widths"][0], fwhm_expected, delta=3.0)

    def test_plateau_flat_top(self):
        y = np.array([0, 1, 5, 5, 5, 1, 0], float)
        r = find_peaks(y, prominence=1.0)
        self.assertEqual(list(r["peaks"]), [3])

    def test_monotonic_has_no_peaks(self):
        self.assertEqual(find_peaks(np.linspace(0, 1, 50), prominence=0.0)["peaks"].size, 0)

    def test_threshold_filters_small_peaks(self):
        r = find_peaks(self.y, prominence=0.6)
        self.assertEqual(list(r["peaks"]), [300])

    @unittest.skipUnless(__import__("importlib").util.find_spec("scipy"), "scipy not installed")
    def test_matches_scipy(self):
        from scipy.signal import find_peaks as sp_find
        y = self.y + np.random.default_rng(1).normal(0, 0.005, self.y.size)
        ours = find_peaks(y, prominence=0.05)
        theirs = sp_find(y, prominence=0.05, width=1)
        self.assertTrue(np.array_equal(ours["peaks"], theirs[0]))
        np.testing.assert_allclose(ours["prominences"], theirs[1]["prominences"], rtol=1e-9)
        np.testing.assert_allclose(ours["widths"], theirs[1]["widths"], rtol=1e-6, atol=1e-6)


class InterpolationAndBaselineTests(unittest.TestCase):
    def test_pchip_monotone_preserving(self):
        x = np.array([0, 1, 2, 3.0])
        y = np.array([0, 0, 1, 1.0])
        xi = np.linspace(0, 3, 25)
        yi = pchip_interp(x, y, xi)
        self.assertTrue(np.all(np.diff(yi) >= -1e-12))
        self.assertTrue(np.all(yi >= -1e-12) and np.all(yi <= 1 + 1e-12))

    def test_pchip_no_extrapolation(self):
        out = pchip_interp(np.array([0, 1.0]), np.array([0, 1.0]), np.array([-1.0, 2.0]))
        self.assertTrue(np.all(np.isnan(out)))

    def test_asls_stays_below_peak(self):
        x = np.linspace(0, 3, 1501)
        y = 0.2 * (x - 1.5) + np.exp(-0.5 * ((x - 1.5) / 0.03) ** 2)
        base = asymmetric_least_squares(y, 1e7, 0.01, 20)
        pk = int(np.argmax(y))
        self.assertLess(base[pk], y[pk] - 0.5)
        self.assertTrue(np.all(np.isfinite(base)))

    def test_huber(self):
        self.assertAlmostEqual(huber(0.5, 1.5), 0.125)
        self.assertAlmostEqual(huber(3.0, 1.5), 1.5 * (3.0 - 0.75))
        self.assertAlmostEqual(huber(-3.0, 1.5), huber(3.0, 1.5))

    def test_mad_sigma_robust_to_outliers(self):
        r = np.random.default_rng(0).normal(0, 1.0, 1000)
        r[0] = 50
        self.assertAlmostEqual(mad_sigma(r), 1.0, delta=0.15)

    def test_centered_cosine_bounds(self):
        a = np.array([1.0, 2, 3, 4])
        self.assertAlmostEqual(centered_cosine(a, a), 1.0)
        self.assertAlmostEqual(centered_cosine(a, -a), 0.0)

    def test_contiguous_runs(self):
        m = np.array([0, 1, 1, 0, 1, 0, 0, 1], bool)
        self.assertEqual(contiguous_runs(m), [(1, 3), (4, 5), (7, 8)])

    def test_trapezoid(self):
        self.assertAlmostEqual(trapezoid(np.array([1.0, 2, 3]), np.array([0.0, 1, 2])), 4.0)


if __name__ == "__main__":
    unittest.main()
