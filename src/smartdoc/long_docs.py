"""Classify a full document with a model trained on short pieces.

The training samples are pieces of at most `window` words (configs/data.yaml),
so a full document is cut the same way, every piece is classified, and the
piece probabilities are combined into one answer.

    from smartdoc.long_docs import DocumentClassifier
    clf = DocumentClassifier("models/deberta-v3-base")
    clf.predict(text)            # {"label": ..., "confidence": ..., "probs": {...}, "pieces": n}
"""
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from smartdoc.cleaning import clean

WINDOW = 60      # same as configs/data.yaml
MIN_WORDS = 5
MAX_PIECES = 64  # a 40k-word file would give ~700 pieces; take this many, spread evenly
MAX_LEN = 128    # the length the model was trained with


def pieces(text, window=WINDOW, min_words=MIN_WORDS, max_pieces=MAX_PIECES):
    """Cut the cleaned text into pieces of `window` words, like the training data.

    The last piece is dropped when it is shorter than half a window (as in training),
    unless it is the only one. Long documents keep `max_pieces` pieces spread evenly,
    always including the first.
    """
    words = clean(text).split()
    if not words:
        return []
    out = [" ".join(words[i:i + window]) for i in range(0, len(words), window)]
    if len(out) > 1 and len(out[-1].split()) < max(min_words, window // 2):
        out = out[:-1]
    if len(out) > max_pieces:
        idx = np.linspace(0, len(out) - 1, max_pieces).round().astype(int)
        out = [out[i] for i in sorted(set(idx))]
    return out


class DocumentClassifier:
    def __init__(self, model_dir, device=None, batch_size=32, temperature=1.0):
        """temperature: logits are divided by it before the softmax (T11 calibration,
        configs/confidence.yaml). 1.0 gives the raw model scores."""
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        self.batch_size = batch_size
        self.temperature = temperature

    @torch.no_grad()
    def probs(self, texts, max_len=MAX_LEN):
        """Softmax probabilities for a list of texts, shape (len(texts), n_labels)."""
        out = []
        for i in range(0, len(texts), self.batch_size):
            enc = self.tokenizer(texts[i:i + self.batch_size], truncation=True, max_length=max_len,
                                 padding=True, return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits.float() / self.temperature
            out.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.labels)))

    def predict_probs(self, text, strategy="mean"):
        """One probability vector for a whole document.

        strategy:
          first  - first piece only (what the T07 notebook measured)
          mean   - average over all pieces (default)
          vote   - share of pieces that pick each class
          max    - the single most confident piece decides
        """
        ps = pieces(text)
        if not ps:
            return np.full(len(self.labels), 1 / len(self.labels)), 0
        if strategy == "first":
            return self.probs(ps[:1])[0], 1
        p = self.probs(ps)
        if strategy == "mean":
            return p.mean(0), len(ps)
        if strategy == "vote":
            return np.bincount(p.argmax(1), minlength=len(self.labels)) / len(p), len(ps)
        if strategy == "max":
            return p[p.max(1).argmax()], len(ps)
        raise ValueError(f"unknown strategy: {strategy}")

    def predict(self, text, strategy="mean"):
        p, n = self.predict_probs(text, strategy)
        k = int(p.argmax())
        return {"label": self.labels[k], "confidence": float(p[k]),
                "probs": dict(zip(self.labels, map(float, p))), "pieces": n}
