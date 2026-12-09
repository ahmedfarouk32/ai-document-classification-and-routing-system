"""Download the Hugging Face training sources into data/raw/.

    python scripts/download_sources.py

Files already on disk are skipped, so it is safe to run again.
The big Kaggle sources (resumes, CFPB, tickets, Enron, CUAD, company documents)
are not downloaded here; see README.
"""
import io
import json
import random
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
HF = "https://huggingface.co"
SEED = 42


def get(url, tries=6):
    req = urllib.request.Request(url, headers={"User-Agent": "smartdoc-downloader"})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code != 429 or attempt == tries - 1:
                raise
            time.sleep(15 * (attempt + 1))


def save(url, dest):
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(get(url))


def parquet_splits(dataset, splits, folder):
    for split in splits:
        save(f"{HF}/api/datasets/{dataset}/parquet/default/{split}/0.parquet", RAW / folder / f"{split}.parquet")


def contracts_syn(shards=200):
    """Synthetic contracts. The converted parquet has ~5 contracts per shard; take the first shards."""
    dest = RAW / "contracts_syn" / "contracts.parquet"
    if dest.exists():
        return
    base = f"{HF}/api/datasets/Azzindani/Legal_Contract_Syn/parquet/default/train/"
    cols = ["corpus_id", "contract_text", "agreement_type", "jurisdiction"]
    with ThreadPoolExecutor(8) as pool:
        parts = list(pool.map(lambda i: pd.read_parquet(io.BytesIO(get(f"{base}{i}.parquet")), columns=cols),
                              range(shards)))
    dest.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(parts, ignore_index=True).to_parquet(dest)


def clinton_emails(n=3000):
    """A random sample of the State Department emails (one .txt per email)."""
    files = json.loads(get(f"{HF}/api/datasets/from-our-page/hillary-clinton-emails-wikileaks"))["siblings"]
    names = sorted(f["rfilename"] for f in files if f["rfilename"].endswith(".txt"))
    names = random.Random(SEED).sample(names, min(n, len(names)))
    base = f"{HF}/datasets/from-our-page/hillary-clinton-emails-wikileaks/resolve/main/"
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda name: save(base + name, RAW / "clinton_emails" / name), names))


def main():
    steps = [
        ("bitext", lambda: parquet_splits("bitext/Bitext-customer-support-llm-chatbot-training-dataset", ["train"], "bitext")),
        ("cover_letters", lambda: parquet_splits("ShashiVish/cover-letter-dataset", ["train", "test"], "cover_letters")),
        ("invoices_ocr", lambda: parquet_splits("mychen76/invoices-and-receipts_ocr_v1", ["train", "valid", "test"], "invoices_ocr")),
        ("contracts_syn", contracts_syn),
        ("clinton_emails", clinton_emails),
    ]
    for name, step in steps:
        print(f"{name} ...", flush=True)
        step()
    print("done")


if __name__ == "__main__":
    main()
