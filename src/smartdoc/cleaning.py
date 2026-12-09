import re
import unicodedata

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Traces that give away the source dataset rather than the document type.
SOURCE_ARTIFACTS = re.compile(
    r"\b[Xx]{2,}\b"            # CFPB redactions: XXXX
    r"|\{\$[\d.,]+\}"          # CFPB amounts: {$250.00}
    r"|\b(?:enron|ect|hou)\b"  # Enron org codes
    r"|\bcompany\s+name\b|\bcity\s*,\s*state\b",  # resume template placeholders
    re.I,
)
PLACEHOLDER = re.compile(r"<[A-Za-z_]+>")  # template slots like <name>, <tel_num>
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
PHONE = re.compile(r"\(?\+?\d[\d\s().-]{7,}\d")
URL = re.compile(r"https?://\S+|www\.\S+")
NUMBER = re.compile(r"\d[\d,./-]*")
SPACES = re.compile(r"\s+")


def _phone(m):
    return "[PHONE]" if sum(c.isdigit() for c in m.group()) >= 10 else m.group()


def clean(text):
    """Light cleaning. Keeps case and punctuation, for transformers."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = SOURCE_ARTIFACTS.sub(" ", text)
    text = PLACEHOLDER.sub(" ", text)
    text = EMAIL.sub("[EMAIL]", text)
    text = PHONE.sub(_phone, text)
    return SPACES.sub(" ", text).strip()


def normalize(text):
    """Heavy normalisation for TF-IDF / LSTM: lowercase, no punctuation or stopwords."""
    text = clean(text).lower()
    text = URL.sub(" ", text)
    text = EMAIL.sub(" ", text)
    text = NUMBER.sub(" num ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    words = [w for w in text.split() if w not in ENGLISH_STOP_WORDS and len(w) > 1 or w == "num"]
    out = []
    for w in words:
        if not (w == "num" and out and out[-1] == "num"):
            out.append(w)
    return " ".join(out)
