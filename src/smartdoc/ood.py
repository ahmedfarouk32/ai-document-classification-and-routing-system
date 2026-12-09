"""T08: out-of-scope scores for the transformer classifier.

Every scorer gives a number per document where HIGHER means MORE LIKELY OUT OF SCOPE.
A document is cut into the same 60-word pieces as in long_docs.py; piece scores are averaged.

  msp          1 - max softmax probability (confidence floor)
  energy       -logsumexp(logits)
  mahalanobis  distance of the piece features to the nearest class mean (shared covariance)
  knn          cosine distance to the k-th nearest training piece

The features are the input of the classification layer (pooled [CLS] after DeBERTa's pooler).
"""
import numpy as np
import torch

from smartdoc.long_docs import MAX_LEN, pieces


@torch.no_grad()
def piece_outputs(clf, texts, max_len=MAX_LEN):
    """Logits and classifier-input features for a list of texts."""
    feats = []
    hook = clf.model.classifier.register_forward_hook(lambda m, inp, out: feats.append(inp[0].float().cpu()))
    logits = []
    try:
        for i in range(0, len(texts), clf.batch_size):
            enc = clf.tokenizer(texts[i:i + clf.batch_size], truncation=True, max_length=max_len,
                                padding=True, return_tensors="pt").to(clf.device)
            logits.append(clf.model(**enc).logits.float().cpu())
    finally:
        hook.remove()
    if not logits:
        n = clf.model.config.num_labels
        return np.zeros((0, n)), np.zeros((0, clf.model.config.hidden_size))
    return torch.cat(logits).numpy(), torch.cat(feats).numpy()


def doc_outputs(clf, docs):
    """Piece logits and features for many documents; `owner[i]` is the document of piece i."""
    all_pieces, owner = [], []
    for d, text in enumerate(docs):
        ps = pieces(text) or [""]
        all_pieces += ps
        owner += [d] * len(ps)
    logits, feats = piece_outputs(clf, all_pieces)
    return logits, feats, np.array(owner)


def per_doc(values, owner, n_docs):
    """Average piece values per document."""
    return np.bincount(owner, weights=values, minlength=n_docs) / np.bincount(owner, minlength=n_docs)


def softmax(logits):
    z = logits - logits.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class OODScorer:
    """Fitted on the training pieces (features + labels); scores pieces."""

    def __init__(self, k=10):
        self.k = k

    def fit(self, feats, labels):
        labels = np.asarray(labels)
        self.classes = np.unique(labels)
        self.means = np.stack([feats[labels == c].mean(0) for c in self.classes])
        centered = feats - self.means[np.searchsorted(self.classes, labels)]
        cov = centered.T @ centered / len(feats)
        cov += 1e-6 * np.trace(cov) / len(cov) * np.eye(len(cov))  # small ridge for a stable inverse
        self.precision = np.linalg.inv(cov)
        self.bank = feats / np.linalg.norm(feats, axis=1, keepdims=True)
        return self

    def mahalanobis(self, feats):
        d = feats[:, None, :] - self.means[None]                    # (n, classes, dim)
        return np.einsum("ncd,de,nce->nc", d, self.precision, d).min(1)

    def knn(self, feats, batch=2048):
        f = feats / np.linalg.norm(feats, axis=1, keepdims=True)
        out = []
        for i in range(0, len(f), batch):
            sim = f[i:i + batch] @ self.bank.T
            out.append(1 - np.partition(sim, -self.k, axis=1)[:, -self.k])
        return np.concatenate(out) if out else np.zeros(0)

    def score(self, logits, feats):
        """Piece-level scores, higher = more out of scope."""
        return {
            "msp": 1 - softmax(logits).max(1),
            "energy": -np.log(np.exp(logits - logits.max(1, keepdims=True)).sum(1)) - logits.max(1),
            "mahalanobis": self.mahalanobis(feats),
            "knn": self.knn(feats),
        }


class OutOfScopeDetector:
    """The method chosen in T08 ("Other class" on the classifier's features).

        det = OutOfScopeDetector(clf)          # clf: long_docs.DocumentClassifier
        det.check(text)  # {"out_of_scope": bool, "score": float, "threshold": float}

    Files come from scripts/eval_ood.py (models/ood/). The threshold flags 5% of in-scope
    validation pieces; on documents from new sources expect about 25% (see the T08 note).
    """

    def __init__(self, clf, ood_dir="models/ood", method="other_class"):
        import json
        from pathlib import Path

        import joblib
        ood_dir = Path(ood_dir)
        self.clf = clf
        self.model = joblib.load(ood_dir / f"{method}.joblib")
        self.threshold = json.load(open(ood_dir / "thresholds.json"))["thresholds"][method]

    def check(self, text):
        logits, feats, owner = doc_outputs(self.clf, [text])
        score = float(self.model.predict_proba(feats)[:, 1].mean())
        return {"out_of_scope": score > self.threshold, "score": score, "threshold": self.threshold}
