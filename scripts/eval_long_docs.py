"""T07: compare ways to classify a full document with the fine-tuned transformer.

    python scripts/eval_long_docs.py [--model models/deberta-v3-base] [--no-mlflow]

Runs on the full texts of data/external/unseen_test.csv (OutOfScope left out,
the classifier has no such class). The T07 notebook only saw the first 60 words.

Writes reports/T07_long_docs.csv (one row per strategy) and
reports/T07_long_docs_predictions.csv (one row per document and strategy),
and logs one MLflow run to the T07-transformer experiment.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from smartdoc.cleaning import clean  # noqa: E402
from smartdoc.long_docs import DocumentClassifier  # noqa: E402


def head_tail(clf, text, head=128, tail=382):
    """First `head` and last `tail` tokens, 512 in all."""
    ids = clf.tokenizer(clean(text), add_special_tokens=False)["input_ids"]
    if len(ids) > head + tail:
        ids = ids[:head] + ids[-tail:]
    return clf.tokenizer.decode(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/deberta-v3-base")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(ROOT / "data" / "external" / "unseen_test.csv")
    df = df[df["label"] != "OutOfScope"].reset_index(drop=True)
    df["words"] = df["text"].map(lambda t: len(clean(t).split()))
    clf = DocumentClassifier(ROOT / args.model)
    labels = clf.labels

    # name -> function(text) -> probability vector
    strategies = {
        "first_60_words": lambda t: clf.predict_probs(t, "first")[0],
        "truncate_128_tokens": lambda t: clf.probs([clean(t)], 128)[0],
        "truncate_512_tokens": lambda t: clf.probs([clean(t)], 512)[0],
        "head_tail_512_tokens": lambda t: clf.probs([head_tail(clf, t)], 512)[0],
        "pieces_mean": lambda t: clf.predict_probs(t, "mean")[0],
        "pieces_vote": lambda t: clf.predict_probs(t, "vote")[0],
        "pieces_max": lambda t: clf.predict_probs(t, "max")[0],
    }

    rows, preds = [], []
    long_docs = df["words"] > 60
    for name, fn in strategies.items():
        start = time.time()
        p = np.stack([fn(t) for t in df["text"]])
        secs = (time.time() - start) / len(df)
        pred = [labels[i] for i in p.argmax(1)]
        ok = df["label"].values == np.array(pred)
        row = {
            "strategy": name,
            "macro_f1": f1_score(df["label"], pred, average="macro"),
            "accuracy": ok.mean(),
            "errors": int((~ok).sum()),
            "acc_long_docs": ok[long_docs].mean(),
            "ms_per_doc": 1000 * secs,
        }
        for lab in labels:
            row["f1_" + lab] = f1_score(df["label"] == lab, np.array(pred) == lab)
        rows.append(row)
        preds.append(pd.DataFrame({"doc_id": df["doc_id"], "source": df["source"], "label": df["label"],
                                   "words": df["words"], "strategy": name, "predicted": pred,
                                   "confidence": p.max(1)}))
        print(f"{name:22s} macro F1 {row['macro_f1']:.3f}  errors {row['errors']:3d}  "
              f"{row['ms_per_doc']:.0f} ms/doc")

    res = pd.DataFrame(rows)
    out = ROOT / "reports"
    res.round(4).to_csv(out / "T07_long_docs.csv", index=False)
    pd.concat(preds).to_csv(out / "T07_long_docs_predictions.csv", index=False)
    print(f"\n{len(df)} documents, {long_docs.sum()} longer than 60 words "
          f"(median {df['words'].median():.0f} words)")
    print(res.round(3).to_string(index=False))

    if not args.no_mlflow:
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        import mlflow
        mlflow.set_tracking_uri("sqlite:///" + (ROOT / "mlflow.db").as_posix())
        mlflow.set_experiment("T07-transformer")
        with mlflow.start_run(run_name="long-doc-strategies"):
            mlflow.log_params({"model_dir": args.model, "eval_set": "unseen_test full text",
                               "n_docs": len(df), "window_words": 60, "max_pieces": 64})
            for r in rows:
                mlflow.log_metrics({f"{r['strategy']}.{k}": v for k, v in r.items()
                                    if k != "strategy" and v == v})
            mlflow.log_artifact(str(out / "T07_long_docs.csv"))
            mlflow.log_artifact(str(out / "T07_long_docs_predictions.csv"))


if __name__ == "__main__":
    main()
