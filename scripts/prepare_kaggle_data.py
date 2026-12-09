"""Put the files the T07 notebook needs in data/kaggle/, ready to upload as a Kaggle dataset.

    python scripts/prepare_kaggle_data.py

The unseen test set is cleaned and cut here, the same way the training samples were
(clean() + first `window` words), so the notebook does not need the src/ code.
"""
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from smartdoc.cleaning import clean  # noqa: E402

OUT = ROOT / "data" / "kaggle"
COLUMNS = ["doc_id", "text", "label", "source"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    window = yaml.safe_load(open(ROOT / "configs" / "data.yaml"))["window"]

    for split in ["train", "val", "test"]:
        df = pd.read_csv(ROOT / "data" / "processed" / f"{split}.csv")
        df[COLUMNS + ["short"]].to_csv(OUT / f"{split}.csv", index=False)
        print(split, len(df))

    unseen = pd.read_csv(ROOT / "data" / "external" / "unseen_test.csv")
    unseen["text"] = unseen["text"].map(clean).str.split().str[:window].str.join(" ")
    unseen[COLUMNS].to_csv(OUT / "unseen_test.csv", index=False)
    print("unseen_test", len(unseen))
    print("written to", OUT)


if __name__ == "__main__":
    main()
