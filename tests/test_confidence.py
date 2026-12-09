import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smartdoc.confidence import (coverage_curve, doc_probs, ece, fit_temperature,  # noqa: E402
                                 load_config, lowest_threshold, needs_review, per_class_thresholds)


class ConfidenceTest(unittest.TestCase):
    def test_doc_probs_averages_pieces_after_temperature(self):
        logits = np.array([[2.0, 0.0], [0.0, 2.0], [4.0, 0.0]])
        p = doc_probs(logits, np.array([0, 0, 1]), 2, temperature=2.0)
        np.testing.assert_allclose(p[0], [0.5, 0.5])
        self.assertAlmostEqual(p[1, 0], 1 / (1 + np.exp(-2.0)))

    def test_temperature_softens_overconfident_scores(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 400)
        noisy = np.where(rng.random(400) < 0.8, y, 1 - y)       # 80% right
        logits = np.eye(2)[noisy] * 10.0                         # but always ~100% sure
        t = fit_temperature(logits, np.arange(400), y)
        self.assertGreater(t, 3)

    def test_ece_zero_when_calibrated(self):
        self.assertAlmostEqual(ece([1.0, 1.0, 0.5, 0.5], [1, 1, 1, 0]), 0.0)

    def test_coverage_curve_most_confident_first(self):
        cov, acc = coverage_curve([0.9, 0.6, 0.8], [1, 0, 1])
        np.testing.assert_allclose(cov, [1 / 3, 2 / 3, 1])
        np.testing.assert_allclose(acc, [1, 1, 2 / 3])

    def test_lowest_threshold(self):
        conf = [0.99, 0.95, 0.9, 0.7, 0.6]
        ok = [1, 1, 1, 0, 1]
        self.assertEqual(lowest_threshold(conf, ok, 0.95, 0.5), 0.9)
        self.assertEqual(lowest_threshold(conf, ok, 0.75, 0.5), 0.5)
        self.assertEqual(lowest_threshold([0.9], [0], 0.95, 0.5), 1.01)

    def test_rare_class_gets_common_threshold(self):
        pred = ["A"] * 20 + ["B"] * 2
        conf = [0.9] * 20 + [0.6, 0.99]
        ok = [1] * 20 + [0, 1]
        th = per_class_thresholds(pred, conf, ok, ["A", "B"], 0.95, 0.5, min_n=10)
        self.assertEqual(th["B"], lowest_threshold(conf, ok, 0.95, 0.5))

    def test_needs_review_with_project_config(self):
        cfg = load_config()
        self.assertEqual(needs_review("Invoice", 0.99, True, cfg), (True, "out_of_scope"))
        self.assertEqual(needs_review("Request", 0.10, False, cfg), (True, "low_confidence"))
        self.assertEqual(needs_review("Contract", 0.999, False, cfg), (False, "auto"))
        t = cfg["department"]["threshold"]
        self.assertEqual(needs_review("Complaint", 0.99, False, cfg, "model", t - 0.01),
                         (True, "low_department_confidence"))
        self.assertEqual(needs_review("Complaint", 0.99, False, cfg, "model", t), (False, "auto"))
        self.assertEqual(needs_review("Complaint", 0.99, False, cfg, "keywords", 1.0), (False, "auto"))
        self.assertTrue(set(cfg["thresholds"]) >= {"Application", "Complaint", "Contract",
                                                   "Correspondence", "Invoice", "Request"})


if __name__ == "__main__":
    unittest.main()
