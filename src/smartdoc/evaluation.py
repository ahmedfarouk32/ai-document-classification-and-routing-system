"""Shared evaluation for the document-type models (T10).

    from smartdoc.evaluation import evaluate, paired_bootstrap
    res = evaluate(y_true, y_pred, labels)   # dict: macro/weighted F1, per class, confusion matrix

Also: adapters that give the three models one interface (`predict_proba(list_of_texts)`),
and `doc_proba` which applies the same full-document rule to every model
(cut into 60-word pieces, average the piece probabilities), so the comparison is fair.
"""
import re

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from smartdoc.cleaning import normalize
from smartdoc.long_docs import pieces


def evaluate(y_true, y_pred, labels):
    """Precision, recall, F1 per class; macro and weighted F1; accuracy; confusion matrix."""
    y_true, y_pred = list(y_true), list(y_pred)
    p, r, f, n = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    per_class = pd.DataFrame({"precision": p, "recall": r, "f1": f, "support": n}, index=labels)
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=labels), index=labels, columns=labels)
    cm.index.name, cm.columns.name = "true", "predicted"
    return {
        "n": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
        "errors": int(sum(a != b for a, b in zip(y_true, y_pred))),
        "per_class": per_class,
        "confusion": cm,
    }


def bootstrap_ci(y_true, y_pred, labels, n_boot=2000, seed=0):
    """95% percentile interval of macro F1, resampling documents."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y_true), (n_boot, len(y_true)))
    s = [f1_score(y_true[i], y_pred[i], labels=labels, average="macro", zero_division=0) for i in idx]
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def paired_bootstrap(y_true, pred_a, pred_b, labels, n_boot=2000, seed=0):
    """Macro F1 difference a - b on the same resampled documents.

    Returns (difference, low, high, share of resamples where a is not better than b).
    """
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y_true), (n_boot, len(y_true)))
    m = lambda y, p: f1_score(y, p, labels=labels, average="macro", zero_division=0)  # noqa: E731
    d = np.array([m(y_true[i], pred_a[i]) - m(y_true[i], pred_b[i]) for i in idx])
    return (m(y_true, pred_a) - m(y_true, pred_b), float(np.percentile(d, 2.5)),
            float(np.percentile(d, 97.5)), float((d <= 0).mean()))


def doc_proba(model, texts):
    """Full-document probabilities: same 60-word pieces for every model, averaged.

    Pieces of all documents are scored in one batch, then averaged per document.
    """
    all_pieces, owner = [], []
    for i, t in enumerate(texts):
        ps = pieces(t) or [""]
        all_pieces += ps
        owner += [i] * len(ps)
    p = model.predict_proba(all_pieces)
    owner = np.asarray(owner)
    return np.stack([p[owner == i].mean(0) for i in range(len(texts))])


# ---------- adapters: predict_proba(list of cleaned pieces) -> (n, n_labels) ----------

class TfidfModel:
    name = "TF-IDF + SVC (T05)"

    def __init__(self, path):
        import joblib
        self.model = joblib.load(path)
        self.labels = list(self.model.classes_)

    def predict_proba(self, texts):
        return self.model.predict_proba([normalize(t) for t in texts])


class LstmModel:
    name = "BiLSTM + GloVe (T06)"

    def __init__(self, path, device=None):
        import torch
        import torch.nn as nn
        self.torch = torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.labels = ck["labels"]
        self.max_len = ck["max_len"]
        self.word_to_id = {w: i for i, w in enumerate(ck["vocabulary"])}
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        class Net(nn.Module):  # same layers as notebooks/T06_lstm.ipynb
            def __init__(s):
                super().__init__()
                s.embedding = nn.Embedding(len(ck["vocabulary"]), ck["embedding_size"], padding_idx=0)
                s.lstm = nn.LSTM(ck["embedding_size"], ck["hidden_size"], batch_first=True,
                                 bidirectional=ck["bidirectional"])
                s.dropout = nn.Dropout(0.3)
                s.classifier = nn.Linear(ck["hidden_size"] * (2 if ck["bidirectional"] else 1),
                                         len(ck["labels"]))

            def forward(s, x, lengths):
                packed = nn.utils.rnn.pack_padded_sequence(s.embedding(x), lengths.cpu(),
                                                           batch_first=True, enforce_sorted=False)
                _, (h, _) = s.lstm(packed)
                h = torch.cat((h[-2], h[-1]), 1) if ck["bidirectional"] else h[-1]
                return s.classifier(h)

        self.net = Net()
        self.net.load_state_dict(ck["model_state"])
        self.net.to(self.device).eval()

    def _encode(self, text):
        ids = [self.word_to_id.get(w, 1) for w in re.findall(r"[a-z]+", str(text).lower())]
        ids = ids[:self.max_len] or [1]
        return ids + [0] * (self.max_len - len(ids)), len(ids)

    def predict_proba(self, texts, batch_size=256):
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = [self._encode(t) for t in texts[i:i + batch_size]]
                x = torch.tensor([e[0] for e in enc]).to(self.device)
                lengths = torch.tensor([e[1] for e in enc])
                out.append(torch.softmax(self.net(x, lengths), 1).cpu().numpy())
        return np.concatenate(out)


class DebertaModel:
    name = "DeBERTa-v3-base (T07)"

    def __init__(self, model_dir):
        from smartdoc.long_docs import DocumentClassifier
        self.clf = DocumentClassifier(model_dir)
        self.labels = self.clf.labels

    def predict_proba(self, texts):
        return self.clf.probs(list(texts))
