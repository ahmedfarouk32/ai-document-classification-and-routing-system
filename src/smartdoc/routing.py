"""T09: route a document to a department.

Two steps:
  1. the T07 transformer predicts the document type;
  2. Application, Contract, Correspondence and Invoice go to their fixed department
     (configs/routing.yaml); Complaints and Requests go to Human Resources when the HR keyword
     rule fires, otherwise by the department step chosen in T09 (models/routing/design.json:
     keyword rules and/or the department model in models/routing/department_model.joblib).

    from smartdoc.long_docs import DocumentClassifier
    from smartdoc.routing import Router
    router = Router(DocumentClassifier("models/deberta-v3-base"))
    router.route(text)
    # {"doc_type": "Complaint", "type_confidence": 0.98, "department": "Finance",
    #  "department_confidence": 0.91, "rule": "model"}   rule: table | hr_rule | keywords | model
"""
from pathlib import Path

import numpy as np
import yaml

from smartdoc.cleaning import normalize
from smartdoc.departments import is_hr_request, suggest_department
from smartdoc.ood import doc_outputs, softmax

ROOT = Path(__file__).resolve().parents[2]
HR = "Human Resources"


def load_config(path=ROOT / "configs" / "routing.yaml"):
    return yaml.safe_load(open(path, encoding="utf8"))


def decide(doc_type, text, dept_probs, dept_classes, config, keyword_margin=None):
    """(department, confidence, rule) for one document, given its type and model probabilities.

    keyword_margin: when set, the keyword rules (departments.suggest_department) decide whenever
    their lead is at least this many keywords; the model decides the rest.
    dept_probs may be None (no model): the configured fallback is used.
    """
    if doc_type in config["fixed"]:
        return config["fixed"][doc_type], 1.0, "table"
    if is_hr_request(text):
        return HR, 1.0, "hr_rule"
    if keyword_margin is not None:
        dept, lead, _ = suggest_department(text)
        if dept is not None and dept != HR and lead >= keyword_margin:
            return dept, 1.0, "keywords"
    if dept_probs is None:
        return config["fallback"], 0.0, "fallback"
    k = int(np.argmax(dept_probs))
    return dept_classes[k], float(dept_probs[k]), "model"


class ZeroShotDepartments:
    """Department probabilities from an NLI zero-shot model (configs/routing.yaml: zero_shot).

    Nothing is trained on our data, so it cannot learn a source's habits. A document is cut into
    the usual 60-word pieces and the piece probabilities are averaged.
    """

    def __init__(self, config, device=None, batch_size=32):
        import torch
        from transformers import pipeline
        zs = config["zero_shot"]
        self.classes_ = sorted(zs["descriptions"])
        self.descriptions = [zs["descriptions"][c] for c in self.classes_]
        self.template = zs["template"]
        device = device if device is not None else (0 if torch.cuda.is_available() else -1)
        self.pipe = pipeline("zero-shot-classification", model=zs["model"], device=device)
        self.batch_size = batch_size

    def predict_proba(self, texts):
        """One row per text (each text scored as one piece), columns in self.classes_ order."""
        texts = [t if t.strip() else "." for t in texts]
        out = self.pipe(texts, self.descriptions, hypothesis_template=self.template, batch_size=self.batch_size)
        out = out if isinstance(out, list) else [out]
        order = {d: i for i, d in enumerate(self.descriptions)}
        probs = np.zeros((len(texts), len(self.classes_)))
        for r, o in enumerate(out):
            for label, score in zip(o["labels"], o["scores"]):
                probs[r, order[label]] = score
        return probs

    def predict_doc_proba(self, docs):
        """Average piece probabilities per document."""
        from smartdoc.long_docs import pieces
        all_p, owner = [], []
        for d, text in enumerate(docs):
            ps = pieces(text) or [""]
            all_p += ps
            owner += [d] * len(ps)
        p = self.predict_proba(all_p)
        owner = np.array(owner)
        return np.stack([p[owner == d].mean(0) for d in range(len(docs))])


class Router:
    """Routing with the design chosen in T09 (models/routing/design.json)."""

    def __init__(self, clf, model_dir=ROOT / "models" / "routing", config=None):
        import json

        import joblib
        model_dir = Path(model_dir)
        self.clf = clf
        self.config = config or load_config()
        self.design = json.load(open(model_dir / "design.json"))
        kind = self.design["input"]
        self.zero_shot = ZeroShotDepartments(self.config) if kind in ("zeroshot", "ensemble") else None
        self.dept_model = None if kind == "zeroshot" else joblib.load(model_dir / "department_model.joblib")
        self.classes = list(self.zero_shot.classes_ if kind == "zeroshot" else self.dept_model.classes_)
        self.type_labels = clf.labels

    def route(self, text):
        logits, feats, _ = doc_outputs(self.clf, [text])
        type_probs = softmax(logits).mean(0)
        doc_type = self.type_labels[int(type_probs.argmax())]
        kind = self.design["input"]
        if kind == "zeroshot":
            dept_probs = self.zero_shot.predict_doc_proba([text])[0]
        elif kind in ("text", "ensemble"):
            dept_probs = self.dept_model.predict_proba([normalize(text)])[0]
            if kind == "ensemble":
                dept_probs = (dept_probs + self.zero_shot.predict_doc_proba([text])[0]) / 2
        else:
            dept_probs = self.dept_model.predict_proba(feats).mean(0)
        dept, conf, rule = decide(doc_type, text, dept_probs, self.classes, self.config,
                                  self.design.get("keyword_margin"))
        return {"doc_type": doc_type, "type_confidence": float(type_probs.max()),
                "department": dept, "department_confidence": conf, "rule": rule}
