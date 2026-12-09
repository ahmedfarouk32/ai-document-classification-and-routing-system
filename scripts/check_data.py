"""Check the training data with fast models before spending GPU time on it.

    python scripts/check_data.py                 # TF-IDF probe
    python scripts/check_data.py --embeddings    # also a sentence-embedding probe

Two probes, both train in seconds to minutes on a CPU:
- tfidf: TF-IDF + logistic regression, sees words only (close to the classical baseline)
- embed: a small pretrained sentence encoder (frozen) + logistic regression,
         a cheap preview of how a fine-tuned transformer could do

Nothing here touches the external test sets.

1. Leave-one-source-out: drop a source from every class, train on the rest,
   test on that source. A big drop means the class depends on that source's style.
2. Suspect labels: samples whose label gets a very low out-of-fold probability.
   Saved to reports/suspect_labels.csv for a manual look.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
ENCODER = "BAAI/bge-small-en-v1.5"


def tfidf_probe():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200_000),
        LogisticRegression(C=2, max_iter=2000),
    )


def embed_probe():
    return LogisticRegression(C=4, max_iter=3000)


def embed(texts, cache):
    """Sentence embeddings, cached next to the data (recomputed when the texts change)."""
    if cache.exists():
        saved = np.load(cache, allow_pickle=True)
        if list(saved["texts"]) == list(texts):
            return saved["vectors"]
    from fastembed import TextEmbedding
    vectors = np.array(list(TextEmbedding(ENCODER).embed(list(texts), batch_size=64)))
    np.savez(cache, texts=np.array(texts, dtype=object), vectors=vectors)
    return vectors


def leave_one_source_out(df, X, make_probe, min_rows=50):
    rows = []
    for source, held_out in df.groupby("source"):
        train = df.index[df["source"] != source]
        pred = pd.Series(make_probe().fit(X[train], df.loc[train, "label"]).predict(X[held_out.index]),
                         index=held_out.index)
        for label, part in held_out.groupby("label"):
            if len(part) < min_rows:
                continue
            p = pred[part.index]
            wrong = p[p != label].value_counts()
            rows.append({
                "label": label,
                "held_out": source,
                "rows": len(part),
                "accuracy": round(float((p == label).mean()), 3),
                "mistaken_for": ", ".join(f"{k} {v}" for k, v in wrong.head(2).items()),
            })
    return pd.DataFrame(rows).sort_values(["label", "held_out"])


def suspect_labels(df, X, make_probe, threshold=0.1, seed=42):
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    proba = cross_val_predict(make_probe(), X, df["label"], groups=df["group_id"], cv=cv, method="predict_proba")
    classes = sorted(df["label"].unique())
    out = df[["doc_id", "label", "source", "text"]].copy()
    out["p_label"] = [proba[i, classes.index(l)] for i, l in enumerate(df["label"])]
    out["predicted"] = [classes[i] for i in proba.argmax(axis=1)]
    return out[out["p_label"] < threshold].sort_values("p_label")


def run(name, df, X, make_probe, is_val):
    model = make_probe().fit(X[~is_val], df.loc[~is_val, "label"])
    f1 = f1_score(df.loc[is_val, "label"], model.predict(X[is_val]), average="macro")
    loso = leave_one_source_out(df, X, make_probe)
    print(f"\n=== {name} ===")
    print(f"validation macro F1 (same sources): {f1:.3f}")
    print("leave-one-source-out (accuracy on the held-out source):")
    print(loso.to_string(index=False))
    print(f"mean: {loso['accuracy'].mean():.3f}")
    loso.to_csv(REPORTS / f"leave_one_source_out_{name}.csv", index=False)
    return loso


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", action="store_true", help="also run the sentence-embedding probe")
    args = parser.parse_args()

    df = pd.concat([pd.read_csv(DATA / "train.csv"), pd.read_csv(DATA / "val.csv")], ignore_index=True)
    is_val = (df["split"] == "val").to_numpy()
    REPORTS.mkdir(exist_ok=True)

    X_tfidf = df["text_classical"].to_numpy()
    run("tfidf", df, X_tfidf, tfidf_probe, is_val)

    suspects = suspect_labels(df, X_tfidf, tfidf_probe)
    suspects.to_csv(REPORTS / "suspect_labels.csv", index=False)
    share = (suspects.groupby("source").size() / df.groupby("source").size()).fillna(0)
    print("\nsuspect labels (out-of-fold p(label) < 0.1), % per source:")
    print((share * 100).round(1).sort_values(ascending=False).to_string())
    print(f"{len(suspects)} of {len(df)} saved to reports/suspect_labels.csv")

    if args.embeddings:
        X_embed = embed(df["text"].tolist(), DATA / "embeddings.npz")
        run("embed", df, X_embed, embed_probe, is_val)


if __name__ == "__main__":
    main()
