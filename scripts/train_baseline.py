"""T05 classical baseline, retrained on the current dataset (data/processed).

    python scripts/train_baseline.py

The original T05 model (team folder, MLflow model SmartDoc-DocumentType-Baseline v1) was
trained on an older 760-document dataset and scores 0.62 macro F1 on today's test set,
so it cannot be compared with the other models. This script keeps the T05 recipe as it was
(TF-IDF word 1-2 grams, sublinear tf, 25k features, min_df 2; the same three classifiers and
settings) and only changes the data. A classifier without predict_proba is wrapped in
sigmoid calibration, since T08 and T11 need probabilities.

Input column: text_classical (normalize() from smartdoc.cleaning). The classifier is picked
on validation macro F1; test and unseen sets are scored once, at the end.

Writes models/baseline_tfidf.joblib, reports/T05_retrained_*.csv and one MLflow run per
classifier in experiment T05-baseline-retrained (shared mlflow.db). The chosen model is
registered as SmartDoc-DocumentType-Baseline.
"""
import os
import sys
from pathlib import Path

import joblib
import skops.io as sio
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from smartdoc.cleaning import clean, normalize  # noqa: E402

SEED = 42
WINDOW = 60
TFIDF = dict(ngram_range=(1, 2), sublinear_tf=True, max_features=25000, min_df=2)
CLASSIFIERS = {  # settings from the T05 note
    "Logistic_Regression": lambda: LogisticRegression(C=2.0, max_iter=2000, random_state=SEED),
    "Linear_SVC": lambda: LinearSVC(C=1.0, random_state=SEED),
    "Complement_Naive_Bayes": lambda: ComplementNB(alpha=0.1),
}


def pipeline(name):
    return Pipeline([("tfidf", TfidfVectorizer(**TFIDF)), ("clf", CLASSIFIERS[name]())])


def scores(y, pred, prefix):
    out = {f"{prefix}_macro_f1": f1_score(y, pred, average="macro"),
           f"{prefix}_weighted_f1": f1_score(y, pred, average="weighted"),
           f"{prefix}_accuracy": float(np.mean(np.asarray(y) == np.asarray(pred)))}
    for lab in sorted(set(y)):
        out[f"{prefix}_f1_{lab}"] = f1_score(np.asarray(y) == lab, np.asarray(pred) == lab)
    return out


def save_predictions(model, df, X, path):
    p = model.predict_proba(X)
    labels = list(model.classes_)
    out = df[["doc_id", "source", "label"]].reset_index(drop=True).copy()
    out["predicted"] = [labels[i] for i in p.argmax(1)]
    out["confidence"] = p.max(1)
    for i, lab in enumerate(labels):
        out["prob_" + lab] = p[:, i]
    out.to_csv(path, index=False)


def main():
    data = {s: pd.read_csv(ROOT / "data" / "processed" / f"{s}.csv") for s in ["train", "val", "test"]}
    for df in data.values():
        df["text_classical"] = df["text_classical"].fillna("")
    unseen = pd.read_csv(ROOT / "data" / "external" / "unseen_test.csv")
    unseen = unseen[unseen["label"] != "OutOfScope"].reset_index(drop=True)
    unseen_full = unseen["text"].map(normalize)
    unseen_60 = unseen["text"].map(lambda t: normalize(" ".join(clean(t).split()[:WINDOW])))

    mlflow.set_tracking_uri("sqlite:///" + (ROOT / "mlflow.db").as_posix())
    if mlflow.get_experiment_by_name("T05-baseline-retrained") is None:
        mlflow.create_experiment("T05-baseline-retrained",
                                 artifact_location=(ROOT / "notebooks" / "mlruns" / "T05").as_uri())
    mlflow.set_experiment("T05-baseline-retrained")

    # 1) compare the three classifiers on validation
    rows, models = [], {}
    for name in CLASSIFIERS:
        model = pipeline(name).fit(data["train"]["text_classical"], data["train"]["label"])
        val = scores(data["val"]["label"], model.predict(data["val"]["text_classical"]), "val")
        models[name] = model
        rows.append({"classifier": name, **val})
        with mlflow.start_run(run_name=name):
            mlflow.log_params({**{f"tfidf_{k}": v for k, v in TFIDF.items()}, "classifier": name,
                               "input": "text_classical", "train_rows": len(data["train"]),
                               "recipe": "T05 (team folder), retrained on data/processed"})
            mlflow.log_metrics(val)
        print(f"{name:24s} val macro F1 {val['val_macro_f1']:.4f}")

    comp = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False)
    comp.round(4).to_csv(ROOT / "reports" / "T05_retrained_val_comparison.csv", index=False)

    # 2) the chosen model: best on validation. T08 and T11 need probabilities, so a classifier
    #    without predict_proba (LinearSVC) is wrapped in 5-fold sigmoid calibration and refit.
    chosen = comp["classifier"].iloc[0]
    model = models[chosen]
    if not hasattr(model, "predict_proba"):
        model = Pipeline([("tfidf", TfidfVectorizer(**TFIDF)),
                          ("clf", CalibratedClassifierCV(CLASSIFIERS[chosen](), method="sigmoid", cv=5))])
        model.fit(data["train"]["text_classical"], data["train"]["label"])
        chosen += "_calibrated"
    chosen_val = scores(data["val"]["label"], model.predict(data["val"]["text_classical"]), "val")
    print(f"\nchosen: {chosen}  val macro F1 {chosen_val['val_macro_f1']:.4f}")

    test_pred = model.predict(data["test"]["text_classical"])
    final = {**scores(data["test"]["label"], test_pred, "test"),
             **scores(unseen["label"], model.predict(unseen_60), "unseen60"),
             **scores(unseen["label"], model.predict(unseen_full), "unseen_full")}
    print(classification_report(data["test"]["label"], test_pred, digits=3))
    for k in ["test_macro_f1", "unseen60_macro_f1", "unseen_full_macro_f1"]:
        print(f"{k:22s} {final[k]:.4f}")

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "models" / "baseline_tfidf.joblib")
    save_predictions(model, data["test"], data["test"]["text_classical"],
                     ROOT / "reports" / "T05_retrained_test_predictions.csv")
    save_predictions(model, unseen, unseen_full, ROOT / "reports" / "T05_retrained_unseen_predictions.csv")

    with mlflow.start_run(run_name=f"final-{chosen}"):
        mlflow.log_params({**{f"tfidf_{k}": v for k, v in TFIDF.items()}, "classifier": chosen,
                           "input": "text_classical", "train_rows": len(data["train"])})
        mlflow.log_metrics({**chosen_val, **final})
        mlflow.log_artifact(str(ROOT / "reports" / "T05_retrained_val_comparison.csv"))
        mlflow.log_artifact(str(ROOT / "reports" / "T05_retrained_test_predictions.csv"), "predictions")
        mlflow.log_artifact(str(ROOT / "reports" / "T05_retrained_unseen_predictions.csv"), "predictions")
        mlflow.sklearn.log_model(model, name="model", registered_model_name="SmartDoc-DocumentType-Baseline",
                                 serialization_format="skops",
                                 skops_trusted_types=sio.get_untrusted_types(data=sio.dumps(model)))


if __name__ == "__main__":
    main()
