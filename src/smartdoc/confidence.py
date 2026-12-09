"""T11: calibrated confidence and the decision "route automatically or send to a person".

    from smartdoc.confidence import load_config, needs_review
    cfg = load_config()                       # configs/confidence.yaml
    clf = DocumentClassifier(model_dir, temperature=cfg["temperature"])
    out = clf.predict(text)
    route = Router(clf).route(text)           # department, its confidence and the rule used
    review, reason = needs_review(out["label"], out["confidence"], ood_flag, cfg,
                                  route["rule"], route["department_confidence"])

Calibration is temperature scaling: the piece logits are divided by one number T
before the softmax, then the piece probabilities are averaged as in long_docs.py.
"""
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[2]


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def doc_probs(logits, owner, n_docs, temperature=1.0):
    """Average of softmax(logits / T) over the pieces of each document."""
    p = softmax(logits / temperature)
    out = np.zeros((n_docs, p.shape[1]))
    np.add.at(out, owner, p)
    return out / np.bincount(owner, minlength=n_docs)[:, None]


def nll(probs, y):
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, None)).mean())


def fit_temperature(logits, owner, y):
    """T that minimises the document-level negative log-likelihood."""
    n = len(y)
    res = minimize_scalar(lambda t: nll(doc_probs(logits, owner, n, np.exp(t)), y),
                          bounds=(np.log(0.05), np.log(50)), method="bounded")
    return float(np.exp(res.x))


def ece(conf, correct, bins=10):
    """Expected calibration error: weighted gap between confidence and accuracy per bin."""
    conf, correct = np.asarray(conf), np.asarray(correct, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    return float(sum(abs(conf[idx == b].mean() - correct[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def brier(probs, y):
    onehot = np.eye(probs.shape[1])[y]
    return float(((probs - onehot) ** 2).sum(1).mean())


def coverage_curve(conf, correct):
    """Documents sorted by confidence, most confident first: (coverage, accuracy of the covered)."""
    order = np.argsort(-np.asarray(conf), kind="stable")
    c = np.asarray(correct, dtype=float)[order]
    k = np.arange(1, len(c) + 1)
    return k / len(c), np.cumsum(c) / k


def lowest_threshold(conf, correct, target, floor):
    """Lowest threshold t >= floor such that accuracy of documents with conf >= t is >= target.

    Returns 1.01 (always review) when no threshold reaches the target.
    """
    conf, correct = np.asarray(conf), np.asarray(correct, dtype=bool)
    for t in np.unique(np.concatenate([[floor], conf[conf >= floor]])):
        keep = conf >= t
        if keep.any() and correct[keep].mean() >= target:
            return float(t)
    return 1.01


def per_class_thresholds(pred, conf, correct, classes, target, floor, min_n=10):
    """One threshold per predicted class (accuracy of the auto-routed >= target).

    A class predicted fewer than `min_n` times has too little evidence for its own
    threshold and gets the single threshold computed on all documents.
    """
    pred, conf, correct = np.asarray(pred), np.asarray(conf), np.asarray(correct)
    common = lowest_threshold(conf, correct, target, floor)
    out = {}
    for c in classes:
        m = pred == c
        out[c] = lowest_threshold(conf[m], correct[m], target, floor) if m.sum() >= min_n else common
    return out


def auto_mask(pred, conf, thresholds):
    return np.array([cf >= thresholds.get(p, 1.01) for p, cf in zip(pred, conf)])


def load_config(path=ROOT / "configs" / "confidence.yaml"):
    with open(path, encoding="utf8") as f:
        return yaml.safe_load(f)


def needs_review(doc_type, confidence, ood_flag, config, dept_rule=None, dept_confidence=None):
    """(True, reason) when a person should check the document, else (False, "auto").

    dept_rule / dept_confidence: the `rule` and `department_confidence` from routing.Router.
    Only a department chosen by the model (rule "model") has a threshold; the table and the
    keyword rules have no score.
    """
    if ood_flag:
        return True, "out_of_scope"
    if confidence < config["thresholds"].get(doc_type, 1.01):
        return True, "low_confidence"
    if dept_rule == "model" and "department" in config:
        if dept_confidence is None or dept_confidence < config["department"]["threshold"]:
            return True, "low_department_confidence"
    return False, "auto"
