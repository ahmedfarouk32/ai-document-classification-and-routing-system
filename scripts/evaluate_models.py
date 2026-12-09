"""T10: compare the document-type models on the same inputs.

Models: TF-IDF + calibrated SVC (T05), BiLSTM + GloVe (T06), DeBERTa-v3-base (T07).
Sets:
  test        - 2,250 held-out pieces from the training sources
  unseen_full - 179 in-scope documents from sources never used in training, full text
                (the 30 out-of-scope ones are left out, as in T05-T07)
  unseen_60   - the same 179 documents, first 60 words only
  real_world  - 18 short in-scope documents written by the team (the 6 out-of-scope ones are T08's)

Every model gets the same pieces: a document is cut into 60-word pieces
(smartdoc.long_docs.pieces) and the piece probabilities are averaged. Test and
real-world texts are at most 60 words, so they are a single piece.

Outputs (reports/):
  T10_comparison.csv       macro / weighted F1, accuracy, errors, 95% interval per model and set
  T10_per_class.csv        precision, recall, F1 per class
  T10_confusion.csv        confusion matrices (long format)
  T10_paired.csv           paired bootstrap: DeBERTa minus each other model
  T10_unseen_by_source.csv accuracy per unseen source
  T10_predictions.csv      every prediction of every model, used for the error analysis
  T10_error_analysis.csv   every DeBERTa error with its cause (causes are read by hand and kept in
                           T10_error_causes.csv; the script stops if an error has no cause)

    python scripts/evaluate_models.py
"""
import os
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from smartdoc.cleaning import clean, normalize  # noqa: E402
from smartdoc.evaluation import (DebertaModel, LstmModel, TfidfModel, bootstrap_ci,  # noqa: E402
                                 doc_proba, evaluate, paired_bootstrap)

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
REPORTS = ROOT / "reports"
KEYS = {"TF-IDF + SVC (T05)": "tfidf", "BiLSTM + GloVe (T06)": "lstm", "DeBERTa-v3-base (T07)": "deberta"}


def load_sets():
    test = pd.read_csv(ROOT / "data" / "processed" / "test.csv")
    unseen = pd.read_csv(ROOT / "data" / "external" / "unseen_test.csv")
    unseen = unseen[unseen["label"] != "OutOfScope"].reset_index(drop=True)
    first60 = unseen.assign(text=unseen["text"].map(lambda t: " ".join(clean(t).split()[:60])))
    real = pd.read_csv(ROOT / "data" / "external" / "real_world_test.csv")
    real = real[real["label"] != "OutOfScope"].reset_index(drop=True)  # out of scope is T08's job
    cols = ["doc_id", "source", "label", "text"]
    return {"test": test[cols], "unseen_full": unseen[cols], "unseen_60": first60[cols],
            "real_world": real[cols]}


def error_analysis(preds):
    """Join the DeBERTa errors with the hand-written causes; fail if any error is missing one."""
    causes = pd.read_csv(REPORTS / "T10_error_causes.csv", dtype=str)
    # unseen_60 is the same documents cut short; the system reads full documents, so it is left out
    err = preds[(preds["deberta_pred"] != preds["label"]) & (preds["set"] != "unseen_60")].copy()
    err["doc_id"] = err["doc_id"].astype(str)
    err = err.merge(causes, on=["set", "doc_id"], how="left")
    missing = err[err["cause"].isna()]
    if len(missing):
        raise SystemExit(f"{len(missing)} DeBERTa errors have no cause in T10_error_causes.csv:\n"
                         + missing[["set", "doc_id"]].to_string(index=False))
    stale = len(causes) - len(err)
    if stale:
        raise SystemExit(f"T10_error_causes.csv has {stale} rows that are no longer errors")
    err["tfidf_also_wrong"] = err["tfidf_pred"] != err["label"]
    err["lstm_also_wrong"] = err["lstm_pred"] != err["label"]
    cols = ["set", "doc_id", "source", "label", "deberta_pred", "deberta_conf", "words", "cause", "note",
            "tfidf_pred", "lstm_pred", "tfidf_also_wrong", "lstm_also_wrong", "text"]
    err[cols].round(3).to_csv(REPORTS / "T10_error_analysis.csv", index=False)
    summary = (err.assign(new_source=err["set"] != "test")
               .pivot_table(index="cause", columns="new_source", values="doc_id", aggfunc="count", fill_value=0)
               .rename(columns={False: "test", True: "new_sources"}))
    summary["total"] = summary.sum(axis=1)
    print(summary.sort_values("total", ascending=False).to_string())
    return err


def main():
    sets = load_sets()
    models = [TfidfModel(ROOT / "models" / "baseline_tfidf.joblib"),
              LstmModel(ROOT / "models" / "lstm.pt"),
              DebertaModel(ROOT / "models" / "deberta-v3-base")]
    labels = models[0].labels
    assert all(m.labels == labels for m in models), "label order differs between models"

    rows, per_class, confusion, preds = [], [], [], []
    for set_name, df in sets.items():
        out = df[["doc_id", "source", "label"]].copy()
        out.insert(0, "set", set_name)
        out["words"] = df["text"].map(lambda t: len(clean(t).split()))
        out["text"] = df["text"]
        for m in models:
            key = KEYS[m.name]
            p = doc_proba(m, df["text"].tolist())
            out[f"{key}_pred"] = [labels[i] for i in p.argmax(1)]
            out[f"{key}_conf"] = p.max(1)
            res = evaluate(df["label"], out[f"{key}_pred"], labels)
            lo, hi = bootstrap_ci(df["label"], out[f"{key}_pred"], labels)
            rows.append({"model": m.name, "set": set_name, "n": res["n"],
                         "macro_f1": res["macro_f1"], "macro_f1_low": lo, "macro_f1_high": hi,
                         "weighted_f1": res["weighted_f1"], "accuracy": res["accuracy"],
                         "errors": res["errors"]})
            per_class.append(res["per_class"].rename_axis("class").reset_index()
                             .assign(model=m.name, set=set_name))
            confusion.append(res["confusion"].stack().rename("count").reset_index()
                             .assign(model=m.name, set=set_name))
            print(f"{set_name:12s} {m.name:24s} macro F1 {res['macro_f1']:.3f} "
                  f"[{lo:.3f}, {hi:.3f}]  errors {res['errors']}")
        preds.append(out)

    # TF-IDF also on the whole unseen document as one input (as in reports/T05_RETRAINED_NOTE.md)
    whole = models[0].model.predict(sets["unseen_full"]["text"].map(normalize))
    res = evaluate(sets["unseen_full"]["label"], whole, labels)
    lo, hi = bootstrap_ci(sets["unseen_full"]["label"], whole, labels)
    rows.append({"model": "TF-IDF + SVC (T05), whole text as one input", "set": "unseen_full",
                 "n": res["n"], "macro_f1": res["macro_f1"], "macro_f1_low": lo, "macro_f1_high": hi,
                 "weighted_f1": res["weighted_f1"], "accuracy": res["accuracy"], "errors": res["errors"]})

    comparison = pd.DataFrame(rows)
    preds = pd.concat(preds, ignore_index=True)

    paired = []
    for set_name in sets:
        d = preds[preds["set"] == set_name]
        for other in ["tfidf", "lstm"]:
            diff, lo, hi, p = paired_bootstrap(d["label"], d["deberta_pred"], d[f"{other}_pred"], labels)
            paired.append({"set": set_name, "comparison": f"deberta - {other}", "macro_f1_diff": diff,
                           "low": lo, "high": hi, "share_not_better": p})
    paired = pd.DataFrame(paired)

    u = preds[preds["set"] == "unseen_full"]
    by_source = (u.assign(**{k: u[f"{k}_pred"] == u["label"] for k in KEYS.values()})
                 .groupby(["source", "label"])[list(KEYS.values())].agg(["sum", "count"]))
    by_source = pd.DataFrame({k: by_source[(k, "sum")].astype(str) + "/" + by_source[(k, "count")].astype(str)
                              for k in KEYS.values()}).reset_index()

    comparison.round(4).to_csv(REPORTS / "T10_comparison.csv", index=False)
    pd.concat(per_class).round(4).to_csv(REPORTS / "T10_per_class.csv", index=False)
    pd.concat(confusion).to_csv(REPORTS / "T10_confusion.csv", index=False)
    paired.round(4).to_csv(REPORTS / "T10_paired.csv", index=False)
    by_source.to_csv(REPORTS / "T10_unseen_by_source.csv", index=False)
    preds.to_csv(REPORTS / "T10_predictions.csv", index=False)
    err = error_analysis(preds)
    print(paired.round(3).to_string(index=False))
    print(by_source.to_string(index=False))

    mlflow.set_tracking_uri("sqlite:///" + (ROOT / "mlflow.db").as_posix())
    if mlflow.get_experiment_by_name("T10-model-comparison") is None:
        mlflow.create_experiment("T10-model-comparison",
                                 artifact_location=(ROOT / "notebooks" / "mlruns" / "T10").as_uri())
    mlflow.set_experiment("T10-model-comparison")
    with mlflow.start_run(run_name="comparison"):
        mlflow.log_params({"inference": "60-word pieces, probabilities averaged", "labels": ",".join(labels)})
        mlflow.log_metric("deberta_errors_analysed", len(err))
        for r in rows[:-1]:
            k = KEYS[r["model"]]
            mlflow.log_metrics({f"{k}_{r['set']}_macro_f1": r["macro_f1"],
                                f"{k}_{r['set']}_weighted_f1": r["weighted_f1"]})
        for f in ["T10_comparison.csv", "T10_per_class.csv", "T10_confusion.csv", "T10_paired.csv",
                  "T10_unseen_by_source.csv", "T10_predictions.csv", "T10_error_causes.csv",
                  "T10_error_analysis.csv"]:
            mlflow.log_artifact(str(REPORTS / f))


if __name__ == "__main__":
    main()
