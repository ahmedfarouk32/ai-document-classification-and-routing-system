"""Collect an evaluation set from public sources that are NOT used in training.

Each class comes from sources the model never saw, picked at random with a fixed
seed. The point is to measure whether a model learned the document type or the
quirks of its training sources.

    python scripts/collect_unseen_test.py

Output: data/external/unseen_test.csv  (+ downloaded files in data/external/unseen_files/)
"""
import gzip
import io
import json
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILES = ROOT / "data" / "external" / "unseen_files"
OUT = ROOT / "data" / "external" / "unseen_test.csv"
HF = "https://huggingface.co"
ROWS_API = "https://datasets-server.huggingface.co"
SEED = 42
PER_SOURCE = 15

rng = random.Random(SEED)


def get(url, tries=4):
    req = urllib.request.Request(url, headers={"User-Agent": "smartdoc-eval-collector"})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code < 500 or attempt == tries - 1:
                raise
            time.sleep(5 * (attempt + 1))


def parquet(dataset, split="train", config="default", shard=0):
    return pd.read_parquet(io.BytesIO(get(f"{HF}/api/datasets/{dataset}/parquet/{config}/{split}/{shard}.parquet")))


def hf_file(dataset, path, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        dest.write_bytes(get(f"{HF}/datasets/{dataset}/resolve/main/{urllib.parse.quote(path)}"))
    return dest


def pdf_text(path):
    import fitz
    with fitz.open(path) as doc:
        return " ".join(page.get_text() for page in doc)


def tidy(text):
    return re.sub(r"\s+", " ", str(text)).strip()


ENGLISH = {"the", "and", "of", "to", "in", "for", "with", "a", "on", "at", "is", "as"}


def is_english(text):
    words = text.lower().split()
    ascii_share = sum(c.isascii() for c in text) / max(len(text), 1)
    return ascii_share > 0.97 and sum(w in ENGLISH for w in words) / max(len(words), 1) > 0.04


def row(text, label, source, ref=""):
    return {"text": tidy(text), "label": label, "source": source, "ref": ref}


def pick(df, n):
    return df.sample(min(n, len(df)), random_state=rng.randint(0, 10**6))


# ---------- Application ----------
def resumes_pdf(n=PER_SOURCE):
    files = json.loads(get(f"{HF}/api/datasets/d4rk3r/resumes-raw-pdf"))["siblings"]
    pdfs = [f["rfilename"] for f in files if f["rfilename"].endswith(".pdf")]
    rng.shuffle(pdfs)
    out = []
    for name in pdfs:
        path = hf_file("d4rk3r/resumes-raw-pdf", name, FILES / "Application" / Path(name).name)
        text = tidy(pdf_text(path))
        if len(text.split()) >= 50 and is_english(text):  # skips scans and non-English CVs
            out.append(row(text, "Application", "resumes_pdf", name))
        if len(out) == n:
            break
    return out


def cover_letters(n=PER_SOURCE):
    lines = pd.concat([parquet("Bharath1121/coverLetters", s) for s in ("train", "validation")])["text"]
    letters, current = [], []
    for line in lines.astype(str).str.replace("﻿", "").str.replace("�", "'"):
        if line.strip().lower().startswith("dear") and current:
            letters.append(" ".join(current))
            current = []
        if line.strip():
            current.append(line.strip())
    letters.append(" ".join(current))
    letters = [l for l in letters if len(l.split()) >= 60]
    return [row(t, "Application", "cover_letters_web") for t in rng.sample(letters, min(n, len(letters)))]


# ---------- Complaint / Request ----------
BANKING_COMPLAINT = {
    "transaction_charged_twice", "card_not_working", "extra_charge_on_statement",
    "wrong_amount_of_cash_received", "card_swallowed", "declined_card_payment",
    "Refund_not_showing_up", "transfer_not_received_by_recipient",
    "balance_not_updated_after_bank_transfer", "card_payment_wrong_exchange_rate",
    "contactless_not_working", "virtual_card_not_working",
}
BANKING_REQUEST = {
    "change_pin", "edit_personal_details", "get_physical_card", "order_physical_card",
    "getting_spare_card", "terminate_account", "getting_virtual_card", "cancel_transfer",
    "get_disposable_virtual_card",
}


def banking77():
    df = parquet("PolyAI/banking77", "test")
    names = json.loads(get(f"{ROWS_API}/info?dataset=PolyAI/banking77"))
    names = names["dataset_info"]["default"]["features"]["label"]["names"]
    df["intent"] = df["label"].map(lambda i: names[i])
    df = df[df["text"].str.split().str.len() >= 6]
    # a complaint describes something that went wrong; questions are left out
    question = df["text"].str.strip().str.endswith("?") | df["text"].str.match(
        r"(?i)\s*(what|how|why|when|where|can|could|does|do|did|is|are|will|should)\b")
    complaints = pick(df[df["intent"].isin(BANKING_COMPLAINT) & ~question], PER_SOURCE)
    requests = pick(df[df["intent"].isin(BANKING_REQUEST)], PER_SOURCE)
    return ([row(t, "Complaint", "banking77", i) for t, i in zip(complaints["text"], complaints["intent"])]
            + [row(t, "Request", "banking77", i) for t, i in zip(requests["text"], requests["intent"])])


def amazon_one_star(n=PER_SOURCE):
    df = parquet("SetFit/amazon_reviews_multi_en", "test")
    df = df[(df["label"].astype(int) == 0) & (df["text"].str.split().str.len() >= 15)]
    return [row(t, "Complaint", "amazon_reviews") for t in pick(df, n)["text"]]


EMAIL_PURPOSE = {
    "Request": ["Request for meeting", "Training request", "Service inquiry"],
    "Correspondence": ["Project update", "Policy update", "Supply chain update", "Follow-up on discussion",
                       "Quarterly review", "Product launch", "Conference invitation"],
}


def business_emails():
    df = parquet("wardacoder/business-email-dataset")
    df["purpose"] = df["input"].str.extract(r"Purpose: ([^\n]+)")[0]
    out = []
    for label, purposes in EMAIL_PURPOSE.items():
        sub = pick(df[df["purpose"].isin(purposes)], PER_SOURCE)
        out += [row(t, label, "business_emails", p) for t, p in zip(sub["output"], sub["purpose"])]
    return out


# ---------- Correspondence ----------
def ubuntu_announce(n=PER_SOURCE):
    out = []
    for year in range(2020, 2026):
        for month in ("January", "February", "March", "April", "May", "June", "July",
                      "August", "September", "October", "November", "December"):
            try:
                raw = gzip.decompress(get(f"https://lists.ubuntu.com/archives/ubuntu-announce/{year}-{month}.txt.gz"))
            except Exception:
                continue
            for msg in re.split(r"\nFrom \S+ at \S+ ", raw.decode("utf-8", "replace")):
                body = msg.split("\n\n", 1)[-1]
                body = re.split(r"\n-- \n|\n_{5,}", body)[0]
                if 40 <= len(body.split()) <= 1500:
                    out.append(row(body, "Correspondence", "ubuntu_announce", f"{year}-{month}"))
    return rng.sample(out, min(n, len(out)))


# ---------- Invoice ----------
def invoice_pdfs(n=2 * PER_SOURCE):
    df = parquet("drew-ipp/invoice-extraction-benchmark", "test")
    df = df[(df["kind"] == "invoice") & (df["render"] == "pdf")]
    out = []
    for name in df["file_name"].sample(frac=1, random_state=SEED):
        path = hf_file("drew-ipp/invoice-extraction-benchmark", "corpus/v1/" + name, FILES / "Invoice" / Path(name).name)
        text = tidy(pdf_text(path))
        if len(text.split()) >= 15:
            out.append(row(text, "Invoice", "invoice_benchmark", name))
        if len(out) == n:
            break
    return out


# ---------- Contract ----------
def sec_contracts(n=2 * PER_SOURCE):
    where = "\"filing_date\">='2022-01-01' AND \"desc\" LIKE '%AGREEMENT%'"
    base = f"{ROWS_API}/filter?dataset=chenghao/sec-material-contracts&config=default&split=train"
    query = f"{base}&where={urllib.parse.quote(where)}"
    total = json.loads(get(f"{query}&length=1"))["num_rows_total"]
    out = []
    for offset in rng.sample(range(total), min(3 * n, total)):
        r = json.loads(get(f"{query}&offset={offset}&length=1"))["rows"][0]["row"]
        text = re.sub(r"<[^>]+>|&nbsp;|&#\d+;", " ", r["file_content"] or "")
        text = tidy(text)
        if len(text.split()) >= 200:
            out.append(row(text, "Contract", "sec_contracts_2022plus", r["file_url"]))
        if len(out) == n:
            break
    return out


# ---------- OutOfScope ----------
def out_of_scope(n=10):
    news = pick(parquet("fancyzhx/ag_news", "test"), n)["text"]
    recipes = parquet("corbt/all-recipes")
    recipes = pick(recipes, n)[recipes.columns[0]]
    clinc = parquet("clinc/clinc_oos", "test", config="plus")
    clinc = pick(clinc[clinc["intent"] == 42], n)["text"]  # 42 = oos
    return ([row(t, "OutOfScope", "ag_news") for t in news]
            + [row(t, "OutOfScope", "recipes") for t in recipes]
            + [row(t, "OutOfScope", "clinc_oos") for t in clinc])


COLLECTORS = [resumes_pdf, cover_letters, banking77, amazon_one_star, business_emails,
              ubuntu_announce, invoice_pdfs, sec_contracts, out_of_scope]


def main():
    rows = []
    for collect in COLLECTORS:
        try:
            got = collect()
        except Exception as e:  # one broken source should not stop the rest
            print(f"[fail] {collect.__name__}: {e}", file=sys.stderr)
            continue
        print(f"[ok]   {collect.__name__}: {len(got)}")
        rows += got
    df = pd.DataFrame(rows).drop_duplicates(subset=["text"])
    df.insert(0, "doc_id", [f"unseen_{i:03d}" for i in range(1, len(df) + 1)])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print()
    print(df.groupby(["label", "source"]).size().to_string())
    print(f"\n{len(df)} documents -> {OUT}")


if __name__ == "__main__":
    main()
