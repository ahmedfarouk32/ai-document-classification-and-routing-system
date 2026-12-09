"""T09: one department definition for every Complaint / Request source.

    python scripts/relabel_departments.py

Each source labelled departments its own way (Bitext by intent, CFPB by product, tickets by a
near-random queue), so models learned the source instead of the topic. This script applies the
guideline in configs/routing.yaml to all of them:

  tickets  content-based labels from data/labels/ticket_departments.csv (rules + manual)
  bitext   intent -> department, following the guideline (a fee is Finance, login and sign-up
           problems are IT, orders / delivery / account changes are Customer Service)
  cfpb     debt, loans, mortgages and money transfers -> Finance; credit reporting -> Customer
           Service; cards and bank accounts -> Finance when the complaint is about money taken
           (charges, fees, refunds, billing, transactions), otherwise Customer Service
  enron / clinton  unchanged (General Administration)

Output: data/labels/departments_unified.csv (group_id, source, original_department, new_department, method)
The original data files are not changed.
"""
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from smartdoc import sources  # noqa: E402

OUT = ROOT / "data" / "labels" / "departments_unified.csv"
F, C, I = "Finance", "Customer Service", "IT & Technical Support"

BITEXT_INTENT = {
    "check_cancellation_fee": F, "check_invoice": F, "get_invoice": F, "check_payment_methods": F,
    "payment_issue": F, "get_refund": F, "track_refund": F, "check_refund_policy": F,
    "recover_password": I, "registration_problems": I,
}  # every other intent (orders, delivery, shipping, account changes, contact, complaint) -> Customer Service

CFPB_FINANCE_PRODUCTS = ("debt collection", "mortgage", "consumer loan", "student loan", "payday loan",
                         "vehicle loan", "money transfer")
CFPB_BY_CONTENT = ("credit card", "bank account", "prepaid card", "checking or savings")
MONEY = re.compile(r"\b(charge[sd]?|fees?|refund\w*|billing|billed|overcharg\w*|transactions?|"
                   r"interest charge\w*|late fee\w*|unauthori[sz]ed (charge|transaction)\w*)\b", re.I)


def cfpb_department(product, text):
    p = product.lower()
    if p.startswith(CFPB_FINANCE_PRODUCTS):
        return F, "product"
    if p.startswith(CFPB_BY_CONTENT):
        hits = {m.group(0).lower() for m in MONEY.finditer(text)}
        return (F if len(hits) >= 2 else C), "content"
    return C, "product"


def main():
    cfg = yaml.safe_load(open(ROOT / "configs" / "data.yaml"))
    path = lambda key: cfg["sources"][key].replace("{team}", cfg["paths"]["team"]).replace("{local}", cfg["paths"]["local"])
    used = pd.concat([pd.read_csv(ROOT / "data" / "processed" / f"{s}.csv", usecols=["group_id", "source", "label", "department"])
                      for s in ["train", "val", "test"]]).drop_duplicates("group_id")
    used = used[used["label"].isin(["Complaint", "Request"])]
    rows = []

    # tickets: the content relabelling already done
    t = pd.read_csv(ROOT / "data" / "labels" / "ticket_departments.csv")
    rows.append(pd.DataFrame({"group_id": t["group_id"], "source": "tickets",
                              "original_department": t["original_department"],
                              "new_department": t["new_department"], "method": "tickets_" + t["method"]}))

    # bitext: intent of each used message (same filtering and index as sources.bitext)
    raw = pd.read_parquet(path("bitext"), columns=["intent"])
    raw = raw[~raw["intent"].isin(sources.BITEXT_SKIP)].reset_index(drop=True)
    b = used[used["source"] == "bitext"].copy()
    b["intent"] = b["group_id"].str.replace("bitext_", "").astype(int).map(raw["intent"])
    rows.append(pd.DataFrame({"group_id": b["group_id"], "source": "bitext", "original_department": b["department"],
                              "new_department": b["intent"].map(BITEXT_INTENT).fillna(C),
                              "method": "intent:" + b["intent"]}))

    # cfpb: product and full complaint text (same sampling as sources.cfpb)
    head = pd.read_csv(path("cfpb"), nrows=0).columns
    text_col = next(c for c in head if c.lower().replace(" ", "_") == "consumer_complaint_narrative")
    product_col = next(c for c in head if c.lower() == "product")
    parts = [ch.dropna(subset=[text_col]) for ch in
             pd.read_csv(path("cfpb"), usecols=[text_col, product_col], chunksize=100_000, low_memory=False)]
    df = pd.concat(parts)
    df = df.sample(min(30000, len(df)), random_state=42).reset_index(drop=True)
    c = used[used["source"] == "cfpb"].copy()
    idx = c["group_id"].str.replace("cfpb_", "").astype(int)
    c["product"] = idx.map(df[product_col]).fillna("")
    c["text"] = idx.map(df[text_col]).fillna("")
    dm = [cfpb_department(p, t) for p, t in zip(c["product"], c["text"])]
    rows.append(pd.DataFrame({"group_id": c["group_id"], "source": "cfpb", "original_department": c["department"],
                              "new_department": [d for d, _ in dm],
                              "method": [f"{m}:{p.lower()}" for (_, m), p in zip(dm, c["product"])]}))

    out = pd.concat(rows, ignore_index=True)
    out.to_csv(OUT, index=False)
    for src, g in out.groupby("source"):
        changed = (g["original_department"] != g["new_department"]).mean()
        print(f"{src:8s} {len(g):5d} documents, {changed:.0%} changed")
        print(pd.crosstab(g["original_department"], g["new_department"]).to_string(), "\n")
    print("->", OUT)


if __name__ == "__main__":
    main()
