"""Build train/val/test from the raw datasets.

    python scripts/build_dataset.py
    python scripts/build_dataset.py --config configs/data.yaml
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smartdoc import dataset  # noqa: E402
from smartdoc.sources import LOADERS  # noqa: E402


def load_sources(cfg):
    dirs = {k: (ROOT / v).resolve() for k, v in cfg["paths"].items()}
    frames = []
    for name, template in cfg["sources"].items():
        path = Path(template.format(**dirs))
        if not path.exists():
            print(f"[skip] {name}: {path} not found")
            continue
        docs = LOADERS[name](path)
        print(f"[ok]   {name}: {len(docs)} documents  {docs['label'].value_counts().to_dict()}")
        frames.append(docs)
    return pd.concat(frames, ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=ROOT / "configs" / "data.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    seed = cfg["seed"]

    docs = load_sources(cfg)
    samples = dataset.to_samples(docs, cfg["window"], cfg["min_words"], cfg["max_chunks"], seed,
                                 short_range=cfg["short_range"])
    df = dataset.balance(samples, cfg["per_class"], seed, short_share=cfg["short_share"])
    df = dataset.split_by_group(df, cfg["split"], seed)
    df.insert(0, "doc_id", range(1, len(df) + 1))

    leaks = dataset.leakage(df)
    if any(leaks.values()):
        raise SystemExit(f"Leakage between splits: {leaks}")

    out = ROOT / cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    for split in dataset.SPLITS:
        df[df.split == split].to_csv(out / f"{split}.csv", index=False)

    report = {
        "rows": len(df),
        "per_class_and_source": {f"{l} / {s}": int(n) for (l, s), n in df.groupby(["label", "source"]).size().items()},
        "per_split": {s: int((df.split == s).sum()) for s in dataset.SPLITS},
        "words_per_sample": df["text"].str.split().str.len().describe()[["min", "mean", "max"]].round(1).to_dict(),
        "leakage": leaks,
        "format_bias": {
            "text": dataset.format_bias(df, "text", seed),
            "text_classical": dataset.format_bias(df, "text_classical", seed),
        },
        "format_by_class": dataset.format_table(df).to_dict(orient="index"),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))

    print()
    print(dataset.format_table(df))
    print(json.dumps({k: report[k] for k in ("rows", "per_class_and_source", "leakage", "format_bias")}, indent=2))


if __name__ == "__main__":
    main()
