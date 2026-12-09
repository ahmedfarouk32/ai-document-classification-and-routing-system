import random

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score

from .cleaning import clean, normalize

SPLITS = ("train", "val", "test")


def chunk(text, window, min_words, max_chunks, rng):
    """Cut a document into pieces of at most `window` words.

    Keeps the first piece and a random sample of the rest, so long documents
    don't crowd out short ones. Later pieces need at least half a window:
    a short tail ("Hope to see you again!") says nothing about the document type.
    """
    words = text.split()
    pieces = [" ".join(words[i:i + window]) for i in range(0, len(words), window)]
    if not pieces or len(pieces[0].split()) < min_words:
        return []
    rest = [p for p in pieces[1:] if len(p.split()) >= max(min_words, window // 2)]
    return [pieces[0]] + rng.sample(rest, min(len(rest), max_chunks - 1))


def to_samples(docs, window, min_words, max_chunks, seed, short_range=(8, 30)):
    """Documents -> samples.

    Besides its full pieces, every document also gives one short sample cut
    from its start (flag `short`). balance() decides how many of each to use.
    """
    rng = random.Random(seed)
    rows = []
    for doc in docs.itertuples(index=False):
        pieces = chunk(clean(doc.text), window, min_words, max_chunks, rng)
        for piece in pieces:
            rows.append({**doc._asdict(), "text": piece, "short": False})
        if pieces:
            n = rng.randint(*short_range)
            if len(pieces[0].split()) > n:
                rows.append({**doc._asdict(), "text": " ".join(pieces[0].split()[:n]), "short": True})
    df = pd.DataFrame(rows)
    df["text_classical"] = df["text"].map(normalize)
    df = df[df["text_classical"] != ""]
    return df.drop_duplicates(subset=["text_classical"]).reset_index(drop=True)


def _take_evenly(rows, n, seed):
    """Take n rows, split as evenly as possible across sources."""
    by_source = {s: g.sample(frac=1, random_state=seed) for s, g in rows.groupby("source")}
    take = {s: 0 for s in by_source}
    left = n
    # hand out the quota round by round so a small source doesn't leave a gap
    while left > 0:
        open_sources = [s for s in by_source if take[s] < len(by_source[s])]
        if not open_sources:
            break
        share = max(1, left // len(open_sources))
        for s in open_sources:
            extra = min(share, len(by_source[s]) - take[s], left)
            take[s] += extra
            left -= extra
    return [by_source[s].head(k) for s, k in take.items()]


def balance(df, per_class, seed, short_share=0.0):
    """Same number of rows per class, and the same share of short samples in every class."""
    if "short" not in df:
        df = df.assign(short=False)
    parts = []
    for _, rows in df.groupby("label"):
        n_short = round(per_class * short_share)
        parts += _take_evenly(rows[rows["short"]], n_short, seed)
        parts += _take_evenly(rows[~rows["short"]], per_class - n_short, seed)
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def split_by_group(df, fractions, seed):
    """Stratified by label; every group_id lands in exactly one split."""
    rng = random.Random(seed)
    split = pd.Series(index=df.index, dtype=object)
    for _, rows in df.groupby("label"):
        sizes = rows.groupby("group_id").size()
        groups = list(sizes.index)
        rng.shuffle(groups)
        groups.sort(key=lambda g: -sizes[g])
        target = [f * len(rows) for f in fractions]
        filled = [0, 0, 0]
        assigned = {}
        for g in groups:
            i = max(range(3), key=lambda k: target[k] - filled[k])
            assigned[g] = SPLITS[i]
            filled[i] += sizes[g]
        split[rows.index] = rows["group_id"].map(assigned)
    return df.assign(split=split)


def leakage(df):
    def shared(col):
        sets = [set(df.loc[df.split == s, col]) for s in SPLITS]
        return len((sets[0] & sets[1]) | (sets[0] & sets[2]) | (sets[1] & sets[2]))
    return {"shared_groups": shared("group_id"), "shared_texts": shared("text_classical")}


def format_features(texts):
    texts = pd.Series(texts).astype(str)
    chars = texts.str.len().clip(lower=1)
    words = texts.str.split().str.len().clip(lower=1)
    return pd.DataFrame({
        "words": words,
        "upper": texts.str.count(r"[A-Z]") / chars,
        "digits": texts.str.count(r"\d") / chars,
        "punct": texts.str.count(r"[^\w\s]") / chars,
        "avg_word_len": chars / words,
    })


def format_bias(df, column="text", seed=42):
    """How well can a model guess the label from format alone (no words)?

    Close to chance is good. Well above it means the classes look different
    on the surface, and a model can score high without reading the content.
    """
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    model = RandomForestClassifier(200, random_state=seed)
    acc = cross_val_score(model, format_features(df[column]), df["label"], groups=df["group_id"], cv=cv).mean()
    return {"accuracy": round(float(acc), 3), "chance": round(1 / df["label"].nunique(), 3)}


def format_table(df, column="text"):
    feats = format_features(df[column]).assign(label=df["label"].values)
    table = feats.groupby("label").mean()
    table[["upper", "digits", "punct"]] *= 100
    return table.round(1)
