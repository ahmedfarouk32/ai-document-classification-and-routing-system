import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smartdoc.evaluation import doc_proba, evaluate, paired_bootstrap  # noqa: E402

LABELS = ["A", "B", "C"]


class FakeModel:
    """Says A for pieces containing 'a', otherwise B."""
    def predict_proba(self, texts):
        return np.array([[1.0, 0.0, 0.0] if "a" in t.split() else [0.0, 1.0, 0.0] for t in texts])


class EvaluateTest(unittest.TestCase):
    def test_metrics_and_confusion(self):
        res = evaluate(["A", "A", "B", "C"], ["A", "B", "B", "C"], LABELS)
        self.assertEqual(res["errors"], 1)
        self.assertAlmostEqual(res["accuracy"], 0.75)
        self.assertEqual(res["confusion"].loc["A", "B"], 1)
        self.assertAlmostEqual(res["per_class"].loc["C", "f1"], 1.0)
        self.assertAlmostEqual(res["macro_f1"], (2 / 3 + 2 / 3 + 1) / 3)

    def test_doc_proba_averages_pieces(self):
        doc = " ".join(["a"] * 60 + ["b"] * 60)   # two pieces: one A, one B
        p = doc_proba(FakeModel(), [doc, "b " * 10])
        np.testing.assert_allclose(p[0], [0.5, 0.5, 0.0])
        np.testing.assert_allclose(p[1], [0.0, 1.0, 0.0])

    def test_paired_bootstrap_sign(self):
        y = ["A", "B", "C"] * 20
        diff, lo, hi, share = paired_bootstrap(y, y, ["A"] * 60, LABELS, n_boot=200)
        self.assertGreater(diff, 0)
        self.assertGreater(lo, 0)
        self.assertEqual(share, 0.0)


if __name__ == "__main__":
    unittest.main()
