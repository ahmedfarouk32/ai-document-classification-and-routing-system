"""T11: calibrate DeBERTa's confidence and choose the auto-routing threshold per class.

1. Piece logits of the T07 model for validation, test, unseen and real-world (cached).
2. Calibration = temperature scaling, three candidates:
     raw          T = 1 (the model as it is)
     val          T fitted on the validation set (same sources as training)
     new_sources  T fitted on the unseen in-scope documents; scored leave-one-source-out
   Chosen: lowest negative log-likelihood on unseen, out of fold.
3. Thresholds: per predicted class, the lowest confidence (>= FLOOR) at which the documents
   routed automatically are right at least TARGET of the time. Picked on the unseen in-scope
   documents (new sources are the hard case); scored leave-one-source-out, compared with a
   single threshold for all classes.
4. The whole flow on unseen + real-world, out-of-scope documents included:
   automatic = not flagged by T08 and confidence >= threshold of the predicted class.

Writes configs/confidence.yaml (keeping the department block that scripts/calibrate_departments.py
adds; run that script after this one) and reports/T11_*.csv, reports/T11_coverage_accuracy.png.

    python scripts/calibrate_confidence.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from smartdoc.confidence import (auto_mask, brier, coverage_curve, doc_probs, ece,  # noqa: E402
                                 fit_temperature, lowest_threshold, nll, per_class_thresholds)

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
MODEL_DIR = ROOT / "models" / "deberta-v3-base"
CACHE = ROOT / "models" / "confidence" / "piece_logits.npz"
REPORTS = ROOT / "reports"
TARGET = 0.95   # accuracy wanted on the documents routed without a person
FLOOR = 0.50    # never route automatically below this confidence


def load_sets():
    val = pd.read_csv(ROOT / "data" / "processed" / "val.csv")
    test = pd.read_csv(ROOT / "data" / "processed" / "test.csv")
    unseen = pd.read_csv(ROOT / "data" / "external" / "unseen_test.csv")
    real = pd.read_csv(ROOT / "data" / "external" / "real_world_test.csv")
    cols = ["doc_id", "source", "label", "text"]
    return {"val": val[cols], "test": test[cols], "unseen": unseen[cols], "real_world": real[cols]}


def piece_logits(sets):
    """{set: (logits, owner)}, from the cache when it matches the sets."""
    sizes = {k: len(v) for k, v in sets.items()}
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        if z["sizes"].item() == sizes:
            return {k: (z[f"{k}_logits"], z[f"{k}_owner"]) for k in sets}, list(z["labels"])
    from smartdoc.long_docs import DocumentClassifier
    from smartdoc.ood import doc_outputs
    clf = DocumentClassifier(MODEL_DIR)
    out = {}
    for k, df in sets.items():
        logits, _, owner = doc_outputs(clf, df["text"].tolist())
        out[k] = (logits, owner)
        print(f"{k}: {len(df)} documents, {len(owner)} pieces")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, sizes=np.array(sizes, dtype=object), labels=np.array(clf.labels),
             **{f"{k}_logits": v[0] for k, v in out.items()}, **{f"{k}_owner": v[1] for k, v in out.items()})
    return out, clf.labels


def subset(logits, owner, keep):
    """Pieces of the kept documents, with owners renumbered 0..n-1."""
    keep = np.asarray(keep)
    new_id = -np.ones(len(keep), dtype=int)
    new_id[keep] = np.arange(keep.sum())
    m = keep[owner]
    return logits[m], new_id[owner[m]]


def scores(probs, y, labels):
    pred = probs.argmax(1)
    conf = probs.max(1)
    ok = pred == y
    return {"accuracy": ok.mean(), "ece": ece(conf, ok), "nll": nll(probs, y), "brier": brier(probs, y),
            "median_conf_wrong": float(np.median(conf[~ok])) if (~ok).any() else np.nan,
            "wrong_at_0.9_or_more": float((conf[~ok] >= 0.9).mean()) if (~ok).any() else np.nan}


def main():
    sets = load_sets()
    raw, labels = piece_logits(sets)
    labels = [str(c) for c in labels]
    idx = {c: i for i, c in enumerate(labels)}

    def in_scope(name):
        df = sets[name]
        keep = (df["label"] != "OutOfScope").to_numpy()
        lg, ow = subset(*raw[name], keep)
        return df[keep].reset_index(drop=True), lg, ow, df.loc[keep, "label"].map(idx).to_numpy()

    data = {k: in_scope(k) for k in sets}
    u_df, u_lg, u_ow, u_y = data["unseen"]
    sources = sorted(u_df["source"].unique())

    # ---------- 1. calibration ----------
    t_val = fit_temperature(data["val"][1], data["val"][2], data["val"][3])
    t_new = fit_temperature(u_lg, u_ow, u_y)
    fold_t = {}
    for s in sources:  # leave one unseen source out
        tr = (u_df["source"] != s).to_numpy()
        fold_t[s] = fit_temperature(*subset(u_lg, u_ow, tr), u_y[tr])
    print(f"T val = {t_val:.3f}, T new sources = {t_new:.3f}, per fold "
          + ", ".join(f"{s} {t:.2f}" for s, t in fold_t.items()))

    def unseen_probs(method):
        if method != "new_sources":
            return doc_probs(u_lg, u_ow, len(u_y), {"raw": 1.0, "val": t_val}[method])
        p = np.zeros((len(u_y), len(labels)))
        for s in sources:
            te = (u_df["source"] == s).to_numpy()
            p[te] = doc_probs(*subset(u_lg, u_ow, te), te.sum(), fold_t[s])
        return p

    temps = {"raw": 1.0, "val": t_val, "new_sources": t_new}
    cal_rows, probs = [], {}
    for method, t in temps.items():
        probs[method] = {"unseen": unseen_probs(method)}
        for k in ["test", "real_world"]:
            _, lg, ow, y = data[k]
            probs[method][k] = doc_probs(lg, ow, len(y), t)
        for k in ["test", "unseen", "real_world"]:
            cal_rows.append({"method": method, "temperature": t, "set": k, "n": len(data[k][3]),
                             **scores(probs[method][k], data[k][3], labels)})
    cal = pd.DataFrame(cal_rows)
    chosen = cal[cal["set"] == "unseen"].sort_values("nll").iloc[0]["method"]
    T = temps[chosen]
    print(cal.round(4).to_string(index=False))
    print("chosen calibration:", chosen, round(T, 3))

    # ---------- 2. thresholds, scored leave-one-source-out ----------
    def fold_probs(s, fit_side):
        """Probabilities of the unseen docs on one side of fold s, with that fold's temperature."""
        t = fold_t[s] if chosen == "new_sources" else T
        m = (u_df["source"] != s).to_numpy() if fit_side else (u_df["source"] == s).to_numpy()
        return m, doc_probs(*subset(u_lg, u_ow, m), m.sum(), t)

    def loso(target):
        """Out-of-fold automatic/review decisions on unseen for a given target accuracy."""
        out = {"per_class": np.zeros(len(u_y), bool), "global": np.zeros(len(u_y), bool)}
        for s in sources:
            tr, p_tr = fold_probs(s, True)
            te, p_te = fold_probs(s, False)
            pred_tr, conf_tr = p_tr.argmax(1), p_tr.max(1)
            ok_tr = pred_tr == u_y[tr]
            th = per_class_thresholds([labels[i] for i in pred_tr], conf_tr, ok_tr, labels, target, FLOOR)
            g = lowest_threshold(conf_tr, ok_tr, target, FLOOR)
            out["per_class"][te] = auto_mask([labels[i] for i in p_te.argmax(1)], p_te.max(1), th)
            out["global"][te] = p_te.max(1) >= g
        return out

    oof = loso(TARGET)
    p_u = probs[chosen]["unseen"]                      # out of fold when chosen == new_sources
    u_ok = p_u.argmax(1) == u_y

    # final thresholds on all unseen in-scope documents
    p_all = doc_probs(u_lg, u_ow, len(u_y), T)
    pred_all, conf_all = [labels[i] for i in p_all.argmax(1)], p_all.max(1)
    ok_all = p_all.argmax(1) == u_y
    thresholds = per_class_thresholds(pred_all, conf_all, ok_all, labels, TARGET, FLOOR)
    global_t = lowest_threshold(conf_all, ok_all, TARGET, FLOOR)
    print("thresholds:", {k: round(v, 3) for k, v in thresholds.items()}, "global:", round(global_t, 3))

    def point(name, auto, ok):
        auto, ok = np.asarray(auto), np.asarray(ok)
        return {"set": name, "n": len(ok), "auto_share": auto.mean(), "auto_n": int(auto.sum()),
                "accuracy_auto": ok[auto].mean() if auto.any() else np.nan,
                "errors_auto": int((auto & ~ok).sum()), "errors_sent_to_review": int((~auto & ~ok).sum()),
                "accuracy_without_review": ok.mean()}

    sweep = []
    for target in [0.90, 0.93, 0.95, 0.97, 0.98, 0.99]:
        o = loso(target)
        for rule, key in [("per class", "per_class"), ("one threshold", "global")]:
            sweep.append({"target": target, "rule": rule, **point("unseen (leave one source out)", o[key], u_ok)})
    sweep = pd.DataFrame(sweep)

    op_rows = [dict(point("unseen (leave one source out)", oof["per_class"], u_ok), rule="per class"),
               dict(point("unseen (leave one source out)", oof["global"], u_ok), rule="one threshold")]
    for k in ["test", "real_world"]:
        p = doc_probs(data[k][1], data[k][2], len(data[k][3]), T)
        ok = p.argmax(1) == data[k][3]
        op_rows.append(dict(point(k, auto_mask([labels[i] for i in p.argmax(1)], p.max(1), thresholds), ok),
                            rule="per class"))
        op_rows.append(dict(point(k, p.max(1) >= global_t, ok), rule="one threshold"))

    # ---------- 3. whole flow with T08, out-of-scope documents included ----------
    ood = pd.read_csv(REPORTS / "T08_ood_scores.csv", dtype={"doc_id": str})
    flow_rows, flow_docs = [], []
    for k, ood_set in [("unseen", "unseen"), ("real_world", "real_world")]:
        df = sets[k]
        p = doc_probs(*raw[k], len(df), T)
        pred = [labels[i] for i in p.argmax(1)]
        ids = df["doc_id"].astype(str) if k == "unseen" else "real_" + df["doc_id"].astype(str)  # T08's ids
        flags = (df.assign(doc_id=ids)
                 .merge(ood[ood["set"] == ood_set][["doc_id", "flag_other_class"]], on="doc_id", how="left"))
        assert flags["flag_other_class"].notna().all(), "T08 scores missing for some documents"
        flag = flags["flag_other_class"].to_numpy().astype(bool)
        auto = ~flag & auto_mask(pred, p.max(1), thresholds)
        ok = np.array(pred) == df["label"].to_numpy()          # out-of-scope is never "right" when routed
        oos = (df["label"] == "OutOfScope").to_numpy()
        flow_rows.append({"set": k, "n": len(df), "out_of_scope": int(oos.sum()),
                          "auto_share": auto.mean(), "accuracy_auto": ok[auto].mean(),
                          "out_of_scope_routed_auto": int((auto & oos).sum()),
                          "in_scope_errors_routed_auto": int((auto & ~ok & ~oos).sum()),
                          "sent_to_review": int((~auto).sum()),
                          "review_reason_out_of_scope": int(flag.sum()),
                          "review_reason_low_confidence": int((~flag & ~auto).sum())})
        flow_docs.append(df.drop(columns="text").assign(set=k, predicted=pred, confidence=p.max(1),
                                                         ood_flag=flag, auto=auto, correct=ok))
    flow = pd.DataFrame(flow_rows)

    # ---------- outputs ----------
    th_rows = []
    for c in labels:
        m = np.array(pred_all) == c
        keep = m & (conf_all >= thresholds[c])
        th_rows.append({"class": c, "threshold": thresholds[c], "unseen_predicted": int(m.sum()),
                        "unseen_auto": int(keep.sum()), "accuracy_auto": ok_all[keep].mean() if keep.any() else np.nan,
                        "errors_predicted_as_class": int((m & ~ok_all).sum())})
    th_df = pd.DataFrame(th_rows)
    op = pd.DataFrame(op_rows)

    cal.round(4).to_csv(REPORTS / "T11_calibration.csv", index=False)
    th_df.round(4).to_csv(REPORTS / "T11_thresholds.csv", index=False)
    op.round(4).to_csv(REPORTS / "T11_operating_points.csv", index=False)
    sweep.round(4).to_csv(REPORTS / "T11_target_sweep.csv", index=False)
    flow.round(4).to_csv(REPORTS / "T11_full_flow.csv", index=False)
    pd.concat(flow_docs).round(4).to_csv(REPORTS / "T11_full_flow_documents.csv", index=False)
    print(th_df.round(3).to_string(index=False))
    print(op.round(3).to_string(index=False))
    print(flow.round(3).to_string(index=False))
    print(sweep.round(3).to_string(index=False))

    config = {
        "model": MODEL_DIR.relative_to(ROOT).as_posix(),
        "temperature": round(T, 4),
        "calibration": chosen,
        "target_accuracy": TARGET,
        "floor": FLOOR,
        "thresholds": {c: round(v, 4) for c, v in thresholds.items()},
        "single_threshold_alternative": round(global_t, 4),
    }
    header = ("# T11: when a document is routed without a person (scripts/calibrate_confidence.py writes this file).\n"
              "# Confidence = DeBERTa probabilities with logits divided by `temperature`, averaged over the\n"
              "# 60-word pieces. A document goes to review when T08 flags it as out of scope, or when its\n"
              "# confidence is below the threshold of its predicted class. 1.01 means always review.\n"
              "# Thresholds were picked on the unseen in-scope documents so the routed ones are right\n"
              "# at least `target_accuracy` of the time. See reports/T11_CONFIDENCE_NOTE.md.\n")
    cfg_path = ROOT / "configs" / "confidence.yaml"
    dept_block = ""  # written by calibrate_departments.py; kept when this script runs again
    if cfg_path.exists() and "\n# Department step" in (old := cfg_path.read_text(encoding="utf8")):
        dept_block = "\n# Department step" + old.split("\n# Department step", 1)[1]
    with open(cfg_path, "w", encoding="utf8") as f:
        f.write(header + yaml.safe_dump(config, sort_keys=False) + dept_block)

    plot(data, probs, chosen, T, u_ok, p_u, op, thresholds, labels)

    import mlflow
    mlflow.set_tracking_uri("sqlite:///" + (ROOT / "mlflow.db").as_posix())
    if mlflow.get_experiment_by_name("T11-confidence") is None:
        mlflow.create_experiment("T11-confidence", artifact_location=(ROOT / "notebooks" / "mlruns" / "T11").as_uri())
    mlflow.set_experiment("T11-confidence")
    with mlflow.start_run(run_name="calibration-and-thresholds"):
        mlflow.log_params({"calibration": chosen, "temperature": round(T, 4), "target_accuracy": TARGET,
                           "floor": FLOOR, "threshold_set": "unseen in-scope"})
        for r in cal_rows:
            mlflow.log_metric(f"{r['method']}_{r['set']}_ece", r["ece"])
        for r in op_rows:
            key = r["set"].split(" ")[0] + "_" + r["rule"].replace(" ", "_")
            mlflow.log_metrics({f"{key}_auto_share": r["auto_share"], f"{key}_accuracy_auto": r["accuracy_auto"]})
        for f in ["T11_calibration.csv", "T11_thresholds.csv", "T11_operating_points.csv", "T11_full_flow.csv",
                  "T11_full_flow_documents.csv", "T11_target_sweep.csv", "T11_coverage_accuracy.png"]:
            mlflow.log_artifact(str(REPORTS / f))
        mlflow.log_artifact(str(ROOT / "configs" / "confidence.yaml"))


def plot(data, probs, chosen, T, u_ok, p_u, op, thresholds, labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e7e7e7"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))

    # left: coverage vs accuracy
    p_t = probs[chosen]["test"]
    for name, p, y, color in [("Test (known sources)", p_t, data["test"][3], BLUE),
                              ("Unseen (new sources)", p_u, data["unseen"][3], ORANGE)]:
        cov, acc = coverage_curve(p.max(1), p.argmax(1) == y)
        a1.plot(cov * 100, acc * 100, color=color, lw=2, label=name)
    a1.axhline(TARGET * 100, color=INK2, lw=1, ls="--")
    a1.text(1, TARGET * 100 + 0.4, f"target {TARGET:.0%}", color=INK2, fontsize=9)
    for setname, color, offset in [("unseen", ORANGE, (52, 91.0)), ("test", BLUE, (3, 92.6))]:
        r = op[(op["rule"] == "per class") & op["set"].str.startswith(setname)].iloc[0]
        x, yv = r["auto_share"] * 100, r["accuracy_auto"] * 100
        a1.plot(x, yv, "o", ms=9, color=color, mec="white", mew=2, zorder=5)
        a1.annotate(f"per-class thresholds, {setname}:\n{r['auto_share']:.0%} automatic, {r['accuracy_auto']:.1%} right",
                    (x, yv), xytext=offset, textcoords="data", fontsize=9, color=INK,
                    arrowprops={"arrowstyle": "-", "color": INK2, "lw": 1})
    a1.text(101, 88.6, "lines = one threshold for all classes", ha="right", fontsize=8.5, color=INK2)
    a1.set_xlabel("Documents routed automatically, most confident first (%)")
    a1.set_ylabel("Accuracy of those documents (%)")
    a1.set_ylim(88, 100.5)
    a1.set_xlim(0, 101)
    a1.grid(color=GRID, lw=0.8)
    a1.legend(frameon=False, loc="lower left")
    a1.set_title("Coverage vs accuracy (calibrated DeBERTa)", loc="left", color=INK, fontsize=11)

    # right: reliability on unseen, before vs after
    edges = np.linspace(0, 1, 11)
    y = data["unseen"][3]
    for name, p, color in [("Raw scores", probs["raw"]["unseen"], BLUE),
                           (f"Calibrated (T = {T:.2f})", p_u, ORANGE)]:
        conf, ok = p.max(1), p.argmax(1) == y
        b = np.clip(np.digitize(conf, edges[1:-1]), 0, 9)
        xs = [conf[b == i].mean() for i in range(10) if (b == i).sum() >= 3]
        ys = [ok[b == i].mean() for i in range(10) if (b == i).sum() >= 3]
        a2.plot(np.array(xs) * 100, np.array(ys) * 100, "-o", color=color, lw=2, ms=8, mec="white", mew=2,
                label=f"{name}, ECE {ece(conf, ok):.3f}")
    a2.plot([0, 100], [0, 100], color=INK2, lw=1, ls="--")
    a2.text(40, 44, "perfect calibration", color=INK2, fontsize=9, rotation=38)
    a2.set_xlabel("Confidence (%)  -  bins with 3+ documents")
    a2.set_ylabel("Share right (%)")
    a2.set_xlim(30, 101)
    a2.set_ylim(30, 101)
    a2.grid(color=GRID, lw=0.8)
    a2.legend(frameon=False, loc="lower right")
    a2.set_title("Reliability on unseen sources (179 documents)", loc="left", color=INK, fontsize=11)

    fig.tight_layout()
    fig.savefig(REPORTS / "T11_coverage_accuracy.png", dpi=150)


if __name__ == "__main__":
    main()
