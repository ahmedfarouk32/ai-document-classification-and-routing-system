"""T08: compare out-of-scope detection methods.

    python scripts/eval_ood.py [--model models/deberta-v3-base] [--no-mlflow]

Thresholds are set on the validation set (in-scope only): each method flags FA_TARGET of it.
The out-of-scope documents are used only to measure, never to choose a threshold.

Evaluation documents (full texts):
  data/external/unseen_test.csv     179 in-scope + 30 OutOfScope (news, recipes, general questions)
  data/external/real_world_test.csv  18 in-scope +  6 OutOfScope (written by the team)

Writes reports/T08_ood_results.csv, reports/T08_ood_scores.csv, models/ood/ (fitted statistics,
thresholds) and one MLflow run in experiment T08-out-of-scope.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from smartdoc.cleaning import normalize  # noqa: E402
from smartdoc.long_docs import DocumentClassifier  # noqa: E402
from smartdoc.ood import OODScorer, doc_outputs, per_doc, piece_outputs  # noqa: E402

FA_TARGET = 0.05   # share of in-scope validation pieces flagged
OOS = "OutOfScope"


def wilson(k, n, z=1.96):
    """95% interval for a proportion k/n."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (c - h, c + h)


def load_eval():
    u = pd.read_csv(ROOT / "data" / "external" / "unseen_test.csv")[["doc_id", "text", "label", "source"]]
    r = pd.read_csv(ROOT / "data" / "external" / "real_world_test.csv")[["doc_id", "text", "label"]]
    r["doc_id"] = "real_" + r["doc_id"].astype(str)
    r["source"] = np.where(r["label"] == OOS, "real_world_oos", "real_world")
    df = pd.concat([u.assign(set="unseen"), r.assign(set="real_world")], ignore_index=True)
    df["is_oos"] = (df["label"] == OOS).astype(int)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/deberta-v3-base")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    out_dir = ROOT / "models" / "ood"
    out_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    clf = DocumentClassifier(ROOT / args.model)
    train = pd.read_csv(ROOT / "data" / "processed" / "train.csv")
    val = pd.read_csv(ROOT / "data" / "processed" / "val.csv")
    test = pd.read_csv(ROOT / "data" / "processed" / "test.csv")
    ev = load_eval()

    # 1) fit on training pieces (features cached: they only depend on the model)
    cache = out_dir / "train_features.npz"
    if cache.exists() and json.loads(str(np.load(cache)["model"])) == args.model:
        tr_feats = np.load(cache)["feats"]
    else:
        print("computing training features ...")
        _, tr_feats = piece_outputs(clf, train["text"].astype(str).tolist())
        np.savez_compressed(cache, feats=tr_feats, model=json.dumps(args.model))
    scorer = OODScorer(k=10).fit(tr_feats, train["label"].map(clf.model.config.label2id).values)

    # 2) piece scores on validation and test (in-scope), document scores on the eval set
    val_logits, val_feats = piece_outputs(clf, val["text"].astype(str).tolist())
    test_logits, test_feats = piece_outputs(clf, test["text"].astype(str).tolist())
    val_scores = scorer.score(val_logits, val_feats)
    test_scores = scorer.score(test_logits, test_feats)
    logits, feats, owner = doc_outputs(clf, ev["text"].tolist())
    piece_scores = scorer.score(logits, feats)
    doc_scores = {m: per_doc(s, owner, len(ev)) for m, s in piece_scores.items()}

    # 2b) "Other class": in-scope vs out-of-scope classifier on the same frozen features,
    #     trained with out-of-scope text of other kinds (scripts/collect_oos_train.py)
    oos_tr = pd.read_csv(ROOT / "data" / "external" / "oos_train.csv")
    _, oos_feats = piece_outputs(clf, oos_tr["text"].astype(str).tolist())
    is_tr = (oos_tr["split"] == "train").values
    other = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))
    other.fit(np.vstack([tr_feats, oos_feats[is_tr]]),
              np.r_[np.zeros(len(tr_feats)), np.ones(is_tr.sum())])
    val_scores["other_class"] = other.predict_proba(val_feats)[:, 1]
    test_scores["other_class"] = other.predict_proba(test_feats)[:, 1]
    doc_scores["other_class"] = per_doc(other.predict_proba(feats)[:, 1], owner, len(ev))
    oos_val_score = other.predict_proba(oos_feats[~is_tr])[:, 1]
    joblib.dump(other, out_dir / "other_class.joblib")

    # 3) TF-IDF baseline (T05), confidence floor on its calibrated probabilities
    base = joblib.load(ROOT / "models" / "baseline_tfidf.joblib")
    val_scores["tfidf_msp"] = 1 - base.predict_proba(val["text_classical"].fillna("")).max(1)
    test_scores["tfidf_msp"] = 1 - base.predict_proba(test["text_classical"].fillna("")).max(1)
    doc_scores["tfidf_msp"] = 1 - base.predict_proba(ev["text"].map(normalize)).max(1)

    # 3b) energy_other: each score becomes its percentile among validation pieces,
    #     and the two percentiles are averaged (fixed rule, nothing tuned on the eval set)
    def pct(m, x):
        return np.searchsorted(np.sort(val_scores[m]), x) / len(val_scores[m])
    combo = ("energy", "other_class")
    val_scores["energy_other"] = np.mean([pct(m, val_scores[m]) for m in combo], 0)
    test_scores["energy_other"] = np.mean([pct(m, test_scores[m]) for m in combo], 0)
    doc_scores["energy_other"] = np.mean([pct(m, doc_scores[m]) for m in combo], 0)
    joblib.dump({m: np.sort(val_scores[m]) for m in combo}, out_dir / "val_reference_scores.joblib")

    # 4) thresholds from validation, metrics on the eval documents
    y = ev["is_oos"].values
    rows, thresholds = [], {}
    for m in doc_scores:
        t = float(np.quantile(val_scores[m], 1 - FA_TARGET))
        thresholds[m] = t
        flag = doc_scores[m] > t
        k, n = int(flag[y == 1].sum()), int((y == 1).sum())
        fa, n_in = int(flag[y == 0].sum()), int((y == 0).sum())
        lo, hi = wilson(k, n)
        rows.append({"method": m, "auroc": roc_auc_score(y, doc_scores[m]),
                     "catch_rate": k / n, "catch_ci_low": lo, "catch_ci_high": hi, "caught": f"{k}/{n}",
                     "false_alarm_rate": fa / n_in, "false_alarms": f"{fa}/{n_in}",
                     "false_alarm_test": float((test_scores[m] > t).mean()), "threshold": t})
        ev[f"score_{m}"] = doc_scores[m]
        ev[f"flag_{m}"] = flag.astype(int)

    t = thresholds["other_class"]
    print(f"other_class sanity check, held-out kinds it was trained on: "
          f"{(oos_val_score > t).mean():.3f} caught (oos_train.csv val split)")
    res = pd.DataFrame(rows)
    res.round(4).to_csv(ROOT / "reports" / "T08_ood_results.csv", index=False)
    ev.drop(columns=["text"]).to_csv(ROOT / "reports" / "T08_ood_scores.csv", index=False)
    print(res.drop(columns=["threshold"]).round(3).to_string(index=False))

    print("\ncaught per out-of-scope source:")
    oos = ev[ev["is_oos"] == 1]
    print(oos.groupby("source")[[f"flag_{m}" for m in doc_scores]].mean().round(2).to_string())
    print("\nfalse alarms per in-scope source:")
    ins = ev[ev["is_oos"] == 0]
    print(ins.groupby("source")[[f"flag_{m}" for m in doc_scores]].sum().to_string())

    # 5) save what the inference service needs
    joblib.dump({"means": scorer.means, "precision": scorer.precision, "classes": scorer.classes},
                out_dir / "mahalanobis.joblib")
    json.dump({"model": args.model, "fa_target_val": FA_TARGET,
               "thresholds": {m: thresholds[m] for m in thresholds}},
              open(out_dir / "thresholds.json", "w"), indent=2)

    if not args.no_mlflow:
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        import mlflow
        mlflow.set_tracking_uri("sqlite:///" + (ROOT / "mlflow.db").as_posix())
        if mlflow.get_experiment_by_name("T08-out-of-scope") is None:
            mlflow.create_experiment("T08-out-of-scope",
                                     artifact_location=(ROOT / "notebooks" / "mlruns" / "T08").as_uri())
        mlflow.set_experiment("T08-out-of-scope")
        with mlflow.start_run(run_name="ood-methods"):
            mlflow.log_params({"model_dir": args.model, "fa_target_val": FA_TARGET, "knn_k": 10,
                               "n_oos": int(y.sum()), "n_in_scope": int((y == 0).sum())})
            for r in rows:
                mlflow.log_metrics({f"{r['method']}.{k}": v for k, v in r.items()
                                    if isinstance(v, float) and v == v})
            mlflow.log_artifact(str(ROOT / "reports" / "T08_ood_results.csv"))
            mlflow.log_artifact(str(ROOT / "reports" / "T08_ood_scores.csv"))
            mlflow.log_artifact(str(out_dir / "thresholds.json"))


if __name__ == "__main__":
    main()
