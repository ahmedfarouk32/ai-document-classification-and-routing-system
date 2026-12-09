"""T10: CPU time per document for the three document-type models.

40 random in-scope unseen documents (full text, 60-word pieces averaged, as in
evaluate_models.py), one document at a time, 4 CPU threads, GPU hidden.
Writes reports/T10_latency.csv.

    python scripts/measure_latency.py
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only, set before torch is imported

import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from smartdoc.evaluation import DebertaModel, LstmModel, TfidfModel, doc_proba  # noqa: E402
from smartdoc.long_docs import pieces  # noqa: E402

THREADS = 4


def main():
    torch.set_num_threads(THREADS)
    u = pd.read_csv(ROOT / "data" / "external" / "unseen_test.csv")
    texts = u[u["label"] != "OutOfScope"].sample(40, random_state=0)["text"].tolist()
    n_pieces = [len(pieces(t)) for t in texts]
    rows = []
    for m in [TfidfModel(ROOT / "models" / "baseline_tfidf.joblib"),
              LstmModel(ROOT / "models" / "lstm.pt", device="cpu"),
              DebertaModel(ROOT / "models" / "deberta-v3-base")]:
        doc_proba(m, texts[:2])  # warm-up
        t = []
        for x in texts:
            s = time.perf_counter()
            doc_proba(m, [x])
            t.append(time.perf_counter() - s)
        rows.append({"model": m.name, "docs": len(texts), "cpu_threads": THREADS,
                     "median_pieces": float(np.median(n_pieces)),
                     "median_ms": round(np.median(t) * 1000, 1),
                     "p90_ms": round(np.percentile(t, 90) * 1000, 1),
                     "max_ms": round(max(t) * 1000, 1)})
        print(rows[-1])
    pd.DataFrame(rows).to_csv(ROOT / "reports" / "T10_latency.csv", index=False)


if __name__ == "__main__":
    main()
