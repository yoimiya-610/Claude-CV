import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from fc_peak_tracking.io.raw_cv import InputError, load_manifest, load_raw_cv
from tests.helpers import cfg, gaussian_peak, triangular_program


class RawCsvTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        E = triangular_program(2.8, 3.6, 50)
        self.E = E
        self.I = gaussian_peak(E, 3.1, 1e-5, 0.03) - 3e-7

    def tearDown(self):
        self.td.cleanup()

    def write(self, name, E, I, sep=","):
        p = self.root / name
        pd.DataFrame({"potential_V": E, "current_A": I}).to_csv(p, index=False, sep=sep)
        return p

    def test_unit_conversion_uA(self):
        self.write("uA.csv", self.E, self.I * 1e6)
        spec = {"sample_id": "S", "file": "uA.csv", "units": {"current": "uA"}}
        tr = load_raw_cv(spec, {}, self.root)
        np.testing.assert_allclose(tr.current_A, self.I, rtol=1e-9, atol=1e-18)
        self.assertIn("current in uA", tr.input_log[0])

    def test_potential_mV_conversion(self):
        self.write("mV.csv", self.E * 1000, self.I)
        tr = load_raw_cv({"sample_id": "S", "file": "mV.csv", "units": {"potential": "mV"}}, {}, self.root)
        np.testing.assert_allclose(tr.potential_V, self.E, rtol=1e-12)

    def test_cathodic_positive_sign_flip(self):
        self.write("c.csv", self.E, self.I)
        tr = load_raw_cv({"sample_id": "S", "file": "c.csv", "current_sign": "cathodic_positive"},
                         {}, self.root)
        np.testing.assert_allclose(tr.current_A, -self.I)

    def test_axis_order_is_preserved(self):
        self.write("o.csv", self.E, self.I)
        tr = load_raw_cv({"sample_id": "S", "file": "o.csv"}, {}, self.root)
        np.testing.assert_allclose(tr.potential_V, self.E, rtol=1e-12)

    def test_missing_column(self):
        self.write("m.csv", self.E, self.I)
        with self.assertRaises(InputError):
            load_raw_cv({"sample_id": "S", "file": "m.csv",
                         "columns": {"potential": "E", "current": "I"}}, {}, self.root)

    def test_non_numeric_rows(self):
        p = self.root / "bad.csv"
        p.write_text("potential_V,current_A\n3.1,foo\n3.2,1e-6\n", encoding="utf-8")
        with self.assertRaises(InputError):
            load_raw_cv({"sample_id": "S", "file": "bad.csv"}, {}, self.root)

    def test_missing_file(self):
        with self.assertRaises(InputError):
            load_raw_cv({"sample_id": "S", "file": "nope.csv"}, {}, self.root)

    def test_temperature_absent_is_not_invented(self):
        self.write("t.csv", self.E, self.I)
        tr = load_raw_cv({"sample_id": "S", "file": "t.csv"}, {}, self.root)
        self.assertIsNone(tr.meta.temperature_K)

    def test_manifest_validation(self):
        good = self.root / "m.yaml"
        good.write_text(yaml.safe_dump({"samples": [{"sample_id": "a", "file": "x.csv"}]}), encoding="utf-8")
        self.assertIn("samples", load_manifest(good))
        bad = self.root / "b.yaml"
        bad.write_text(yaml.safe_dump({"samples": []}), encoding="utf-8")
        with self.assertRaises(InputError):
            load_manifest(bad)


class PdfVectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:  # pragma: no cover
            raise unittest.SkipTest("matplotlib not available")
        from fc_peak_tracking.simulation import RedoxSystem, simulate_cv
        E = np.concatenate([np.linspace(2.8, 3.5, 400), np.linspace(3.5, 2.8, 400)])
        sim = simulate_cv(E, RedoxSystem(E0_V=3.15), scan_rate_V_s=0.005, area_cm2=0.07,
                          temperature_K=298.15)
        cls.td = tempfile.TemporaryDirectory()
        cls.pdf = Path(cls.td.name) / "cv.pdf"
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(E, sim.I_A * 1e6, color="b", lw=1.2)
        ax.set_xlabel("Potential (V)")
        ax.set_ylabel("Current (uA)")
        fig.savefig(cls.pdf)
        plt.close(fig)

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def test_inspect_finds_curve_and_x_calibration(self):
        from fc_peak_tracking.io.pdf_vector import inspect_pdf
        rep = inspect_pdf(self.pdf)
        self.assertTrue(rep["pages"])
        curves = rep["pages"][0]["curves"]
        self.assertTrue(curves)
        self.assertIsNotNone(curves[0]["x_calibration"])
        self.assertLess(curves[0]["x_calibration"]["max_residual"], 0.01)

    def test_uncalibrated_y_is_not_invented(self):
        from fc_peak_tracking.io.pdf_vector import load_pdf_cv
        tr = load_pdf_cv({"file": str(self.pdf), "sample_id": "P", "page": 1,
                          "current_unit": "uA", "reference_id": "as_exported"}, Path("."))
        self.assertFalse(tr.meta.current_unit_known)
        self.assertTrue(any("arbitrary axis units" in line for line in tr.input_log))

    def test_peaks_recovered_from_vector_pdf(self):
        from fc_peak_tracking.assignment.confidence import finalize_assignment
        from fc_peak_tracking.io.pdf_vector import load_pdf_cv
        from fc_peak_tracking.workflow import analyze_cv
        tr = load_pdf_cv({"file": str(self.pdf), "sample_id": "P", "page": 1, "current_unit": "uA",
                          "reference_id": "as_exported", "source_type": "pdf_vector"}, Path("."))
        local = analyze_cv(tr, cfg())
        rec = finalize_assignment(local, None, cfg())
        self.assertIsNotNone(rec["E_pa_V"])
        self.assertAlmostEqual(rec["E_pa_V"], 3.178, delta=0.01)
        self.assertAlmostEqual(rec["E_pc_V"], 3.122, delta=0.01)
        codes = [f["code"] for f in rec["qc_flags"]]
        self.assertIn("PDF_DIGITIZED", codes)
        self.assertNotEqual(rec["assignment_status"], "accepted")

    def test_explicit_calibration_is_used(self):
        from fc_peak_tracking.io.pdf_vector import load_pdf_cv
        tr = load_pdf_cv({"file": str(self.pdf), "sample_id": "P", "page": 1, "current_unit": "uA",
                          "y_calibration": {"y1": 52.35, "I1": 6.0, "y2": 227.45, "I2": -4.0}},
                         Path("."))
        self.assertTrue(tr.meta.current_unit_known)
        self.assertLess(tr.current_A.min(), 0)
        self.assertGreater(tr.current_A.max(), 0)


if __name__ == "__main__":
    unittest.main()


class ChiTextTests(unittest.TestCase):
    """CHI760E text export: header settings, table, instrument peaks."""

    SAMPLE = """Oct. 3, 2024   09:54:56\r
Cyclic Voltammetry\r
File: 3-5mvs-2.9-3.5\r
Data Source:  Experiment\r
Instrument Model:  CHI760E\r
Header: \r
Note: \r
\r
Init E (V) = 3\r
High E (V) = 3.5\r
Low E (V) = 2.9\r
Final E (V) = 3\r
Init P/N = N\r
Scan Rate (V/s) = 0.005\r
Segment = 4\r
Sample Interval (V) = 0.002\r
Quiet Time (sec) = 2\r
\r
Results:\r
\r
Channel 1:\r
Segment 1:\r
\r
Segment 2:\r
Ep = 3.163V\r
ip = 3.057e-5A\r
Ah = 4.356e-4C\r
\r
Segment 3:\r
Ep = 3.071V\r
ip = -3.051e-5A\r
Ah = -4.712e-4C\r
\r
Potential/V, Current/A\r
\r
2.999, -3.302e-6\r
2.997, -3.290e-6\r
2.995, -3.237e-6\r
"""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        (self.root / "sub").mkdir()
        self.path = self.root / "sub" / "3-5mvs-2.9-3.5.txt"
        self.path.write_text(self.SAMPLE, encoding="utf-8")

    def tearDown(self):
        self.td.cleanup()

    def test_header_and_table(self):
        from fc_peak_tracking.io.chi_text import read_chi_text
        parsed = read_chi_text(self.path)
        self.assertEqual(parsed["header"]["scan_rate_V_s"], 0.005)
        self.assertEqual(parsed["header"]["segments"], 4)
        self.assertAlmostEqual(parsed["header"]["low_E_V"], 2.9)
        self.assertEqual(parsed["potential_unit"], "V")
        np.testing.assert_allclose(parsed["potential_V"], [2.999, 2.997, 2.995])
        self.assertAlmostEqual(parsed["current_A"][0], -3.302e-6)

    def test_instrument_peaks_are_kept_as_evidence(self):
        from fc_peak_tracking.io.chi_text import load_chi_cv
        tr = load_chi_cv({"sample_id": "S", "file": "sub/3-5mvs-2.9-3.5.txt"}, {}, self.root)
        peaks = tr.meta.extra["instrument_peaks"]
        eps = [p["ep_V"] for p in peaks if p.get("ep_V") is not None]
        self.assertEqual(eps, [3.163, 3.071])
        self.assertEqual(tr.meta.scan_rate_V_s, 0.005)
        self.assertTrue(any("auxiliary evidence" in line for line in tr.input_log))

    def test_cathodic_positive_sign_is_applied(self):
        from fc_peak_tracking.io.chi_text import load_chi_cv
        tr = load_chi_cv({"sample_id": "S", "file": "sub/3-5mvs-2.9-3.5.txt",
                          "current_sign": "cathodic_positive"}, {}, self.root)
        self.assertAlmostEqual(tr.current_A[0], 3.302e-6)

    def test_manifest_root_key_resolves_files(self):
        import yaml
        from fc_peak_tracking.batch import load_samples
        man = {"root": "sub", "defaults": {"input_type": "chi"},
               "samples": [{"sample_id": "S", "file": "3-5mvs-2.9-3.5.txt"}]}
        p = self.root / "m.yaml"
        p.write_text(yaml.safe_dump(man), encoding="utf-8")
        traces, failures = load_samples(p)
        self.assertEqual(failures, [])
        self.assertEqual(len(traces), 1)
        self.assertEqual(traces[0].meta.sample_id, "S")
