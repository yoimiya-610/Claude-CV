"""Regression fixtures from the specification (section 11).

These numbers are the *historical AI blind judgement*.  They are a regression
fixture and a sanity anchor, not ground truth and not training data: production
code must not contain them, and the pipeline is not expected to reproduce them
mechanically.
"""
import json
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "fc_peak_tracking"
DATA_CANDIDATES = [REPO / "tests" / "regression" / "data" / "all-families.pdf",
                   REPO.parent / "all-families.pdf",
                   REPO / "data" / "all-families.pdf"]

# (system, ratio, cv_id, Epa, Epc, historical confidence)
HISTORICAL = [
    ("LiFSI/DME", "1:4", "CV002", 3.389, 3.320, "high"),
    ("LiFSI/DME", "1:8.9", "CV007", 3.431, 3.374, "high"),
    ("DME-PC", "0:4", "CV010", 3.157, 3.069, "high"),
    ("DME-PC", "1:3", "CV013", 3.231, 3.139, "high"),
    ("DME-PC", "2:2", "CV016", 3.279, 3.203, "high"),
    ("DME-PC", "3:1", "CV019", 3.339, 3.263, "high"),
    ("DME-DX", "1:3", "CV022", 3.383, 3.007, "low"),
    ("DME-DX", "2:2", "CV031", 3.278, 3.040, "low"),
    ("DME-DX", "3:1", "CV035", 3.347, 3.239, "high"),
    ("DME-EMC", "0:4", "CV038", 3.213, 3.119, "high"),
    ("DME-EMC", "1:3", "CV041", 3.267, 3.151, "high"),
    ("DME-EMC", "2:2", "CV044", 3.295, 3.213, "high"),
    ("DME-EMC", "3:1", "CV047", 3.365, 3.265, "high"),
    ("DME-FEC", "0:4", "CV051", 2.999, None, "low"),
    ("DME-FEC", "1:3", "CV055", 3.091, 3.019, "medium"),
    ("DME-FEC", "2:2", "CV058", None, None, "undetermined"),
    ("DME-FEC", "3:1", "CV064", 3.329, 3.247, "medium"),
    ("DME-FEMC", "0:4", "CV068", 3.073, 2.957, "high"),
    ("DME-FEMC", "1:3", "CV072", 3.171, 3.023, "medium"),
    ("DME-FEMC", "2:2", "CV075", 3.248, 3.158, "medium"),
    ("DME-FEMC", "3:1", "CV079", 3.328, 3.254, "high"),
    ("DME-SFL", "0:4", "CV086", 3.237, 3.165, "high"),
    ("DME-SFL", "1:3", "CV089", 3.269, 3.189, "high"),
    ("DME-SFL", "2:2", "CV093", 3.301, 3.219, "high"),
    ("DME-SFL", "3:1", "CV096", 3.335, 3.257, "high"),
    ("DME-THF", "0:4", "CV099", 3.389, 3.221, "medium"),
    ("DME-THF", "1:3", "CV103", 3.321, 3.245, "high"),
    ("DME-THF", "2:2", "CV106", 3.429, 3.233, "medium"),
    ("DME-THF", "3:1", "CV114", 3.363, 3.291, "high"),
]

# potentials that appear only in the historical table (no physical meaning)
HISTORICAL_ONLY = {3.389, 3.320, 3.355, 3.431, 3.374, 3.403, 3.157, 3.069, 3.113, 3.231, 3.139,
                   3.185, 3.279, 3.203, 3.241, 3.339, 3.263, 3.301, 3.383, 3.007, 3.195, 3.278,
                   3.040, 3.159, 3.347, 3.239, 3.293, 3.213, 3.119, 3.166, 3.267, 3.151, 3.209,
                   3.295, 3.254, 3.365, 3.315, 2.999, 3.091, 3.019, 3.055, 3.329, 3.247, 3.288,
                   3.073, 2.957, 3.015, 3.171, 3.023, 3.097, 3.248, 3.158, 3.291, 3.328, 3.237,
                   3.165, 3.201, 3.269, 3.189, 3.229, 3.219, 3.260, 3.335, 3.257, 3.296, 3.221,
                   3.305, 3.321, 3.245, 3.283, 3.429, 3.233, 3.331, 3.363, 3.327}


class HistoricalFixtureTests(unittest.TestCase):
    def test_table_shape_matches_spec(self):
        self.assertEqual(len(HISTORICAL), 29)
        complete = [r for r in HISTORICAL if r[3] is not None and r[4] is not None]
        self.assertEqual(len(complete), 27)
        self.assertEqual(sum(1 for r in HISTORICAL if r[3] and not r[4]), 1)
        self.assertEqual(sum(1 for r in HISTORICAL if r[3] is None and r[4] is None), 1)

    def test_no_historical_potential_in_production_code(self):
        offenders = []
        for path in SRC.rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            for value in sorted(HISTORICAL_ONLY):
                literal = f"{value:.3f}"
                if literal in text:
                    offenders.append(f"{path.relative_to(REPO)}:{literal}")
        self.assertEqual(offenders, [], "historical blind-judgement potentials must not be hard-coded")

    def test_no_fixed_search_default(self):
        from fc_peak_tracking.config import load_config
        cfg = load_config()
        self.assertIsNone(cfg.get("peak_detection.absolute_search_window_V"))

    @unittest.skipUnless(any(p.exists() for p in DATA_CANDIDATES),
                         "all-families.pdf not present: regression on the historical figure skipped")
    def test_pdf_report_is_generated(self):
        from fc_peak_tracking.io.pdf_vector import inspect_pdf
        pdf = next(p for p in DATA_CANDIDATES if p.exists())
        rep = inspect_pdf(pdf)
        out = REPO / "tests" / "regression" / "data" / "pdf_inspection.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        self.assertTrue(rep["pages"])


if __name__ == "__main__":
    unittest.main()
