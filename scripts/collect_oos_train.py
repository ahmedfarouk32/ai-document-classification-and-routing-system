"""T08: collect out-of-scope TRAINING text for the "Other class" method.

    python scripts/collect_oos_train.py

The kinds of text here are deliberately different from the out-of-scope documents used to
measure (news, recipes, general questions, and the team's sports / weather / code / textbook /
menu examples), so the measurement checks that the detector generalises to kinds of text it
never saw. One exception is unavoidable: the team's real-world set has one code snippet.

  wikitext   encyclopedic paragraphs (Salesforce/wikitext, wikitext-103 test)
  pubmed     biomedical abstracts (qiaojin/PubMedQA, pqa_labeled)
  code       Python tasks and solutions (openai/openai_humaneval, google-research-datasets/mbpp)
  poetry     poems (merve/poetry)

Documents are cut exactly like the training data (60-word pieces + one short cut per document),
capped at PER_SOURCE samples per source, and split 80/20 by document into train / val.

Output: data/external/oos_train.csv  (text, source, group_id, short, split)
"""
import random
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from collect_unseen_test import parquet  # noqa: E402
from smartdoc.dataset import to_samples  # noqa: E402

OUT = ROOT / "data" / "external" / "oos_train.csv"
SEED = 42
PER_SOURCE = 1000


def wikitext():
    lines = parquet("Salesforce/wikitext", "test", "wikitext-103-raw-v1")["text"].str.strip()
    lines = lines[~lines.str.startswith("=") & (lines.str.split().str.len() >= 40)]
    # undo wikitext's tokenisation ("word , word", "@-@"), so spacing is not a giveaway
    text = (lines.str.replace(" @-@ ", "-").str.replace(" @,@ ", ",").str.replace(" @.@ ", ".")
            .str.replace(r" ([,.;:!?)\]'])", r"\1", regex=True).str.replace(r"([(\[]) ", r"\1", regex=True)
            .str.replace(" n't", "n't").str.replace(" 's", "'s"))
    return pd.DataFrame({"text": text, "source": "wikitext"})


def pubmed():
    df = parquet("qiaojin/PubMedQA", "train", "pqa_labeled")
    text = df["context"].map(lambda c: " ".join(c["contexts"])) + " " + df["long_answer"]
    return pd.DataFrame({"text": text, "source": "pubmed"})


def code():
    he = parquet("openai/openai_humaneval", "test", "openai_humaneval")
    mb = parquet("google-research-datasets/mbpp", "test", "full")
    text = pd.concat([he["prompt"] + he["canonical_solution"], "# " + mb["text"] + "\n" + mb["code"]])
    return pd.DataFrame({"text": text.values, "source": "code"})


def poetry():
    df = parquet("merve/poetry", "train", "default")
    return pd.DataFrame({"text": df["content"], "source": "poetry"})


def main():
    cfg = yaml.safe_load(open(ROOT / "configs" / "data.yaml"))
    rng = random.Random(SEED)
    parts = []
    for collect in [wikitext, pubmed, code, poetry]:
        docs = collect().dropna().reset_index(drop=True)
        docs["group_id"] = docs["source"] + "_" + docs.index.astype(str)
        docs["label"] = "OutOfScope"
        samples = to_samples(docs, cfg["window"], cfg["min_words"], cfg["max_chunks"], SEED,
                             tuple(cfg["short_range"]))
        samples = samples.sample(min(PER_SOURCE, len(samples)), random_state=SEED)
        groups = sorted(samples["group_id"].unique())
        rng.shuffle(groups)
        val_groups = set(groups[:len(groups) // 5])
        samples["split"] = samples["group_id"].map(lambda g: "val" if g in val_groups else "train")
        print(f"{collect.__name__:9s} {len(docs):5d} docs -> {len(samples):5d} samples")
        parts.append(samples)
    df = pd.concat(parts, ignore_index=True)[["text", "source", "group_id", "short", "split"]]
    df.to_csv(OUT, index=False)
    print(df.groupby(["source", "split"]).size().unstack().to_string())
    print(f"\n{len(df)} samples -> {OUT}")


if __name__ == "__main__":
    main()
