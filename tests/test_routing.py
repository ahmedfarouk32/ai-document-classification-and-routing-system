import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smartdoc.departments import is_hr_request, suggest_department  # noqa: E402
from smartdoc.routing import decide, load_config  # noqa: E402

CLASSES = ["Customer Service", "Finance", "General Administration", "IT & Technical Support"]


class RoutingTest(unittest.TestCase):
    def setUp(self):
        self.config = load_config()

    def test_fixed_types_use_the_table(self):
        for doc_type, dept in self.config["fixed"].items():
            self.assertEqual(decide(doc_type, "any text", None, None, self.config)[:3:2], (dept, "table"))

    def test_hr_rule_comes_before_the_model(self):
        probs = np.array([0.9, 0.05, 0.03, 0.02])
        out = decide("Request", "I would like to request annual leave next week", probs, CLASSES, self.config)
        self.assertEqual(out[0], "Human Resources")

    def test_confident_keywords_decide_then_model(self):
        probs = np.array([0.7, 0.1, 0.1, 0.1])  # model says Customer Service
        it = "After the software update the server crashed and users get a login error"
        self.assertEqual(decide("Complaint", it, probs, CLASSES, self.config, keyword_margin=2)[0],
                         "IT & Technical Support")
        self.assertEqual(decide("Complaint", "it does not work", probs, CLASSES, self.config, keyword_margin=2)[0],
                         "Customer Service")

    def test_no_model_falls_back(self):
        self.assertEqual(decide("Complaint", "hello", None, None, self.config)[0], self.config["fallback"])

    def test_keyword_helpers(self):
        self.assertEqual(suggest_department("billing error on my invoice, please refund")[0], "Finance")
        self.assertIsNone(suggest_department("hello there")[0])
        self.assertTrue(is_hr_request("question about my payroll"))
        self.assertFalse(is_hr_request("my card does not work"))


if __name__ == "__main__":
    unittest.main()
