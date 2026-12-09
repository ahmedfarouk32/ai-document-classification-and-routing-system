import random
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smartdoc import dataset  # noqa: E402
from smartdoc.cleaning import clean, normalize  # noqa: E402
from smartdoc.sources import email_body  # noqa: E402


class CleaningTest(unittest.TestCase):
    def test_clean_keeps_case_and_removes_source_traces(self):
        text = "Dear Sam, the XXXX charge from Enron ECT was wrong. Call 555-123-4567 or a@b.com"
        out = clean(text)
        self.assertIn("Dear Sam", out)
        for trace in ("XXXX", "Enron", "ECT", "555", "a@b.com"):
            self.assertNotIn(trace, out)

    def test_normalize(self):
        self.assertEqual(normalize("The total is $1,200.50 and 300 more!"), "total num")


class EmailTest(unittest.TestCase):
    def test_drops_headers_and_quoted_reply(self):
        raw = "From: a@x.com\nSubject: hi\n\nSee you at 3.\n\n-----Original Message-----\nold text"
        self.assertEqual(email_body(raw), "See you at 3.")


class DatasetTest(unittest.TestCase):
    def setUp(self):
        rng = random.Random(0)
        rows = []
        for label in ("A", "B"):
            for doc in range(40):
                words = " ".join("".join(rng.choices("abcdefgh", k=6)) for _ in range(130))
                rows.append({"text": words, "label": label, "source": f"src_{label}",
                             "group_id": f"{label}_{doc}", "department": "x", "priority": "unknown"})
        self.docs = pd.DataFrame(rows)

    def test_chunk_respects_limits(self):
        pieces = dataset.chunk(" ".join(["w"] * 500), 60, 30, 3, random.Random(0))
        self.assertEqual(len(pieces), 3)
        self.assertTrue(all(30 <= len(p.split()) <= 60 for p in pieces))

    def test_pipeline_has_no_leakage_and_is_balanced(self):
        samples = dataset.to_samples(self.docs, 60, 30, 3, seed=0)
        df = dataset.balance(samples, per_class=50, seed=0)
        df = dataset.split_by_group(df, (0.7, 0.15, 0.15), seed=0)
        self.assertEqual(df["label"].value_counts().to_dict(), {"A": 50, "B": 50})
        self.assertEqual(dataset.leakage(df), {"shared_groups": 0, "shared_texts": 0})
        self.assertTrue(df["split"].notna().all())

    def test_balance_shares_quota_across_sources(self):
        df = pd.DataFrame({"label": ["A"] * 100, "source": ["s1"] * 10 + ["s2"] * 90,
                           "text": map(str, range(100))})
        counts = dataset.balance(df, per_class=40, seed=0)["source"].value_counts().to_dict()
        self.assertEqual(counts, {"s1": 10, "s2": 30})


if __name__ == "__main__":
    unittest.main()
