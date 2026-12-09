"""The whole document decision in one call: type, out of scope, department, review.

    from smartdoc.pipeline import Pipeline
    pipe = Pipeline()              # loads every model once (about 20 s)
    pipe.analyze(text)             # one JSON-ready dict, see `analyze`

It puts together the parts chosen in T07-T11:
  type        DeBERTa-v3-base, full document as 60-word pieces, calibrated (configs/confidence.yaml)
  out of scope  "Other class" detector (models/ood/, T08)
  department  routing table, HR and keyword rules, TF-IDF + zero-shot model (models/routing/, T09)
  review      per-class and department thresholds (configs/confidence.yaml, T11)

The other AI services (summary, sentiment, priority, duplicates, explanation) belong to other tasks.
They plug in with `register_service(name, fn)`: fn(text, result) returns any JSON value, and it shows
up under result["services"][name]. A service that is not registered is reported as not connected.
"""
import json
import time
from pathlib import Path

import numpy as np

from smartdoc.cleaning import normalize
from smartdoc.confidence import doc_probs, load_config as load_confidence, needs_review
from smartdoc.ood import doc_outputs
from smartdoc.routing import ZeroShotDepartments, decide, load_config as load_routing

ROOT = Path(__file__).resolve().parents[2]
PLANNED_SERVICES = ["summary", "sentiment", "priority", "duplicates", "explanation"]
_services = {}


def register_service(name, fn):
    """Add an AI service: fn(text, result) -> JSON value."""
    _services[name] = fn


class Pipeline:
    def __init__(self, root=ROOT):
        import joblib

        from smartdoc.long_docs import DocumentClassifier
        root = Path(root)
        self.confidence = load_confidence(root / "configs" / "confidence.yaml")
        self.routing = load_routing(root / "configs" / "routing.yaml")
        self.clf = DocumentClassifier(root / self.confidence["model"])
        self.types = self.clf.labels
        self.temperature = self.confidence["temperature"]

        ood_dir = root / "models" / "ood"
        self.ood_model = joblib.load(ood_dir / "other_class.joblib")
        self.ood_threshold = json.load(open(ood_dir / "thresholds.json"))["thresholds"]["other_class"]

        route_dir = root / "models" / "routing"
        self.design = json.load(open(route_dir / "design.json"))
        kind = self.design["input"]
        self.zero_shot = ZeroShotDepartments(self.routing) if kind in ("zeroshot", "ensemble") else None
        self.dept_model = None if kind == "zeroshot" else joblib.load(route_dir / "department_model.joblib")
        self.dept_classes = list(self.zero_shot.classes_ if kind == "zeroshot" else self.dept_model.classes_)

    def _department_probs(self, text, feats):
        kind = self.design["input"]
        if kind == "zeroshot":
            return self.zero_shot.predict_doc_proba([text])[0]
        if kind == "features":
            return self.dept_model.predict_proba(feats).mean(0)
        p = self.dept_model.predict_proba([normalize(text)])[0]
        if kind == "ensemble":
            p = (p + self.zero_shot.predict_doc_proba([text])[0]) / 2
        return p

    def analyze(self, text):
        start = time.perf_counter()
        text = text or ""
        logits, feats, owner = doc_outputs(self.clf, [text])           # one DeBERTa pass
        type_probs = doc_probs(logits, owner, 1, self.temperature)[0]
        k = int(type_probs.argmax())
        doc_type, type_conf = self.types[k], float(type_probs[k])

        ood_score = float(self.ood_model.predict_proba(feats)[:, 1].mean())
        ood_flag = ood_score > self.ood_threshold

        dept_probs = None
        if doc_type in self.routing["content_routed"]:
            dept_probs = self._department_probs(text, feats)
        department, dept_conf, rule = decide(doc_type, text, dept_probs, self.dept_classes, self.routing,
                                             self.design.get("keyword_margin"))
        review, reason = needs_review(doc_type, type_conf, ood_flag, self.confidence, rule, dept_conf)

        result = {
            "doc_type": doc_type,
            "type_confidence": round(type_conf, 4),
            "type_threshold": self.confidence["thresholds"].get(doc_type),
            "type_probabilities": {t: round(float(p), 4) for t, p in zip(self.types, type_probs)},
            "out_of_scope": bool(ood_flag),
            "out_of_scope_score": round(ood_score, 4),
            "department": department,
            "department_confidence": round(float(dept_conf), 4),
            "department_rule": rule,
            "department_probabilities": (None if dept_probs is None else
                                         {d: round(float(p), 4) for d, p in zip(self.dept_classes, dept_probs)}),
            "needs_review": review,
            "review_reason": reason,
            "pieces": int(len(owner)),
            "words": len(text.split()),
        }
        services = {}
        for name in PLANNED_SERVICES + [n for n in _services if n not in PLANNED_SERVICES]:
            if name not in _services:
                services[name] = {"status": "not_connected"}
                continue
            try:
                services[name] = {"status": "ok", "value": _services[name](text, result)}
            except Exception as e:  # a broken service must not break the main decision
                services[name] = {"status": "error", "error": str(e)}
        result["services"] = services
        result["seconds"] = round(time.perf_counter() - start, 3)
        return result


if __name__ == "__main__":
    import sys
    print(json.dumps(Pipeline().analyze(" ".join(sys.argv[1:]) or "Please refund the duplicate charge."),
                     indent=2))
