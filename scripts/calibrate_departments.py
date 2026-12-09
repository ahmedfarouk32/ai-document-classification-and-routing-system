"""T11 (second part): when is the department of a Complaint or Request trusted without a person?

The department step (T09, design hybrid_ensemble) decides in this order: Human Resources keyword
rule -> keyword rules with a lead of 2 or more -> average of TF-IDF and zero-shot probabilities.
The rules have no score, so they are checked by their accuracy; the model step gets a threshold.

Measured with the TRUE document type (Complaint or Request), so the type step's own errors are
not counted twice: those are handled by the type thresholds in configs/confidence.yaml.

Threshold: the lowest model confidence (>= FLOOR) at which the model-routed documents of the
validation set are right at least TARGET of the time. Validation is used because its department
labels come from the written relabelling rules (scripts/relabel_departments.py); the unseen
department labels were proposed automatically and never reviewed by a person, so they are only
used to report.

Adds `department` to configs/confidence.yaml and writes reports/T11_departments*.csv.

    python scripts/calibrate_departments.py
"""
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from smartdoc.cleaning import normalize  # noqa: E402
from smartdoc.confidence import coverage_curve, ece, lowest_threshold  # noqa: E402
from smartdoc.routing import ZeroShotDepartments, decide, load_config  # noqa: E402

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
CR = ["Complaint", "Request"]
TARGET = 0.95
FLOOR = 0.5
REPORTS = ROOT / "reports"


def load_sets(config):
    relabel = pd.read_csv(ROOT / "data" / "labels" / "departments_unified.csv")
    new = dict(zip(relabel["group_id"], relabel["new_department"]))
    out = {}
    for s in ["val", "test"]:
        df = pd.read_csv(ROOT / "data" / "processed" / f"{s}.csv")
        df = df[df["label"].isin(CR)].copy()
        df["dept"] = [new.get(g, d) for g, d in zip(df["group_id"], df["department"])]
        out[s] = df[["doc_id", "source", "label", "text", "dept"]]
    u = pd.read_csv(ROOT / "data" / "external" / "unseen_test.csv")
    lab = pd.read_csv(ROOT / "data" / "external" / "unseen_departments.csv")
    u = u[u["label"].isin(CR)].merge(lab[["doc_id", "department"]], on="doc_id", how="left")
    out["unseen (labels not reviewed)"] = u.rename(columns={"department": "dept"})[
        ["doc_id", "source", "label", "text", "dept"]]
    r = pd.read_csv(ROOT / "data" / "external" / "real_world_test.csv")
    r = r[r["label"].isin(CR)].assign(source="real_world").rename(columns={"department": "dept"})
    out["real_world"] = r[["doc_id", "source", "label", "text", "dept"]]
    for df in out.values():
        assert df["dept"].notna().all()
    return out


def main():
    config = load_config()
    design = json.load(open(ROOT / "models" / "routing" / "design.json"))
    assert design["design"] == "hybrid_ensemble", "this script follows the T09 design hybrid_ensemble"
    tfidf = joblib.load(ROOT / "models" / "routing" / "department_model.joblib")
    zs = ZeroShotDepartments(config)
    assert list(zs.classes_) == list(tfidf.classes_)
    classes = list(tfidf.classes_)

    rows, docs = [], []
    for name, df in load_sets(config).items():
        texts = df["text"].astype(str).tolist()
        probs = (tfidf.predict_proba([normalize(t) for t in texts]) + zs.predict_doc_proba(texts)) / 2
        out = [decide(ty, t, p, classes, config, design["keyword_margin"])
               for ty, t, p in zip(df["label"], texts, probs)]
        d = df.drop(columns="text").assign(set=name, predicted=[o[0] for o in out],
                                           confidence=[o[1] for o in out], rule=[o[2] for o in out])
        d["correct"] = d["predicted"] == d["dept"]
        docs.append(d)
        print(name, len(d), "accuracy", round(d["correct"].mean(), 3))
    docs = pd.concat(docs, ignore_index=True)

    val_model = docs[(docs["set"] == "val") & (docs["rule"] == "model")]
    threshold = lowest_threshold(val_model["confidence"], val_model["correct"], TARGET, FLOOR)
    print("department threshold:", round(threshold, 4))
    docs["auto"] = (docs["rule"] != "model") | (docs["confidence"] >= threshold)

    by_rule = (docs.groupby(["set", "rule"], sort=False)
               .agg(n=("correct", "size"), accuracy=("correct", "mean")).reset_index())
    for name, d in docs.groupby("set", sort=False):
        m = d[d["rule"] == "model"]
        rows.append({"set": name, "n": len(d), "accuracy_without_review": d["correct"].mean(),
                     "auto_share": d["auto"].mean(), "accuracy_auto": d.loc[d["auto"], "correct"].mean(),
                     "errors_auto": int((d["auto"] & ~d["correct"]).sum()),
                     "errors_sent_to_review": int((~d["auto"] & ~d["correct"]).sum()),
                     "model_routed": len(m), "model_ece": ece(m["confidence"], m["correct"]) if len(m) else np.nan})
    summary = pd.DataFrame(rows)

    curves = []
    for name, d in docs[docs["rule"] == "model"].groupby("set", sort=False):
        cov, acc = coverage_curve(d["confidence"], d["correct"])
        curves.append(pd.DataFrame({"set": name, "coverage": cov, "accuracy": acc,
                                    "confidence": np.sort(d["confidence"].to_numpy())[::-1]}))

    docs.round(4).to_csv(REPORTS / "T11_departments_documents.csv", index=False)
    by_rule.round(4).to_csv(REPORTS / "T11_departments_by_rule.csv", index=False)
    summary.round(4).to_csv(REPORTS / "T11_departments.csv", index=False)
    pd.concat(curves).round(4).to_csv(REPORTS / "T11_departments_coverage.csv", index=False)
    print(by_rule.round(3).to_string(index=False))
    print(summary.round(3).to_string(index=False))

    path = ROOT / "configs" / "confidence.yaml"
    text = open(path, encoding="utf8").read()
    text = text.split("\n# Department step")[0].rstrip("\n") + "\n"
    dept = {"department": {"threshold": round(threshold, 4), "target_accuracy": TARGET, "floor": FLOOR,
                           "applies_to": "Complaint and Request documents routed by the department model "
                                         "(rule == model); table, HR rule and keyword rules have no score"}}
    text += ("\n# Department step (scripts/calibrate_departments.py): a Complaint or Request whose department\n"
             "# comes from the model with confidence below this threshold goes to review.\n")
    text += yaml.safe_dump(dept, sort_keys=False)
    open(path, "w", encoding="utf8").write(text)

    import mlflow
    mlflow.set_tracking_uri("sqlite:///" + (ROOT / "mlflow.db").as_posix())
    mlflow.set_experiment("T11-confidence")
    with mlflow.start_run(run_name="department-threshold"):
        mlflow.log_params({"design": design["design"], "target_accuracy": TARGET, "floor": FLOOR,
                           "threshold_set": "val", "threshold": round(threshold, 4)})
        for r in rows:
            key = r["set"].split(" ")[0]
            mlflow.log_metrics({f"{key}_auto_share": r["auto_share"], f"{key}_accuracy_auto": r["accuracy_auto"]})
        for f in ["T11_departments.csv", "T11_departments_by_rule.csv", "T11_departments_documents.csv",
                  "T11_departments_coverage.csv"]:
            mlflow.log_artifact(str(REPORTS / f))
        mlflow.log_artifact(str(path))


if __name__ == "__main__":
    main()
