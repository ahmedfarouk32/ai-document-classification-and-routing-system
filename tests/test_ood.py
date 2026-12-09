import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smartdoc.ood import OODScorer, per_doc, softmax  # noqa: E402


class OODTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.feats = np.vstack([rng.normal(0, 1, (200, 8)), rng.normal(5, 1, (200, 8))])
        self.labels = np.r_[np.zeros(200, int), np.ones(200, int)]
        self.scorer = OODScorer(k=5).fit(self.feats, self.labels)

    def test_far_points_score_higher(self):
        near = np.zeros((1, 8))
        far = np.full((1, 8), 30.0)
        self.assertLess(self.scorer.mahalanobis(near)[0], self.scorer.mahalanobis(far)[0])
        far_dir = np.r_[np.full(4, 1.0), np.full(4, -1.0)][None] * 5  # a direction no class uses
        self.assertLess(self.scorer.knn(self.feats[:1])[0], self.scorer.knn(far_dir)[0])

    def test_confident_logits_have_lower_msp_and_energy(self):
        logits = np.array([[10.0, 0, 0], [0.1, 0, 0]])
        s = self.scorer.score(logits, np.zeros((2, 8)))
        self.assertLess(s["msp"][0], s["msp"][1])
        self.assertLess(s["energy"][0], s["energy"][1])

    def test_per_doc_averages_pieces(self):
        np.testing.assert_allclose(per_doc(np.array([1.0, 3.0, 5.0]), np.array([0, 0, 1]), 2), [2.0, 5.0])

    def test_softmax_rows_sum_to_one(self):
        np.testing.assert_allclose(softmax(np.array([[1.0, 2.0], [1000.0, 0.0]])).sum(1), [1, 1])


if __name__ == "__main__":
    unittest.main()
