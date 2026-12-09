"""One loader per raw dataset.

Every loader returns a DataFrame with: text, label, source, group_id, department, priority.
group_id marks the original document (or mailbox) so its pieces never end up in two splits.
"""
import ast
import email
import json
import re
from pathlib import Path

import pandas as pd

COLUMNS = ["text", "label", "source", "group_id", "department", "priority"]

TICKET_DEPARTMENT = {
    "technical support": "IT & Technical Support",
    "it support": "IT & Technical Support",
    "product support": "IT & Technical Support",
    "service outages and maintenance": "IT & Technical Support",
    "billing and payments": "Finance",
    "human resources": "Human Resources",
    "customer service": "Customer Service",
    "returns and exchanges": "Customer Service",
    "sales and pre-sales": "Customer Service",
    "general inquiry": "General Administration",
}
FINANCE_PRODUCTS = ("debt collection", "mortgage", "consumer loan", "student loan", "payday loan", "vehicle loan")


def _frame(**cols):
    df = pd.DataFrame(cols)
    df["text"] = df["text"].astype(str)
    return df[df["text"].str.strip() != ""][COLUMNS].reset_index(drop=True)


def resumes(path):
    df = pd.read_csv(path, usecols=["ID", "Resume_str"]).dropna()
    return _frame(text=df["Resume_str"], label="Application", source="resume",
                  group_id="resume_" + df["ID"].astype(str),
                  department="Human Resources", priority="unknown")


def cfpb(path, max_rows=30000, seed=42):
    """CFPB complaints. Works with the Kaggle copy and the official consumerfinance.gov export."""
    head = pd.read_csv(path, nrows=0).columns
    text_col = next(c for c in head if c.lower().replace(" ", "_") == "consumer_complaint_narrative")
    product_col = next(c for c in head if c.lower() == "product")
    parts = []
    for chunk in pd.read_csv(path, usecols=[text_col, product_col], chunksize=100_000, low_memory=False):
        parts.append(chunk.dropna(subset=[text_col]))
    df = pd.concat(parts)
    df = df.sample(min(max_rows, len(df)), random_state=seed).reset_index(drop=True)
    product = df[product_col].fillna("").str.lower()
    department = product.map(lambda p: "Finance" if p.startswith(FINANCE_PRODUCTS) else "Customer Service")
    return _frame(text=df[text_col], label="Complaint", source="cfpb",
                  group_id="cfpb_" + df.index.astype(str),
                  department=department, priority="unknown")


def tickets(folder):
    """Support tickets, English only. Incident -> Complaint, Request -> Request.

    'Problem' and 'Change' are left out: their labels mix questions, requests and complaints.
    """
    parts = []
    for f in sorted(Path(folder).glob("*.csv")):
        df = pd.read_csv(f, low_memory=False)
        if not {"type", "language", "body"} <= set(df.columns):
            continue
        parts.append(df[df["language"] == "en"])
    df = pd.concat(parts).drop_duplicates(subset=["body"])
    df = df[df["type"].isin(["Incident", "Request"])].dropna(subset=["body"]).reset_index(drop=True)

    priority = df["priority"].str.lower()
    return _frame(text=df["subject"].fillna("") + "\n" + df["body"],
                  label=df["type"].map({"Incident": "Complaint", "Request": "Request"}),
                  source="tickets", group_id="ticket_" + df.index.astype(str),
                  department=df["queue"].str.lower().map(TICKET_DEPARTMENT).fillna("Customer Service"),
                  priority=priority.where(priority.isin(["low", "medium", "high"]), "unknown"))


REPLY = re.compile(
    r"-{3,}\s*(original message|forwarded by)"
    r"|^on .{5,80} wrote:\s*$"
    r"|^from:.*\n.*sent:"
    r"|^.*\d{2}/\d{2}/\d{4}\s+\d{1,2}:\d{2}(:\d{2})?\s*([AP]M)?",  # Lotus Notes: "Name@ORG 04/30/2001 09:24 AM"
    re.I | re.M)


def email_body(raw):
    """Only the new text of an email: no headers, no quoted replies or forwards."""
    msg = email.message_from_string(str(raw))
    body = msg.get_payload()
    if msg.is_multipart() or not isinstance(body, str):
        return ""
    cut = REPLY.search(body)
    if cut:
        body = body[:cut.start()]
    return "\n".join(line for line in body.splitlines() if not line.lstrip().startswith(">")).strip()


ACTIONS = ("send|forward|provide|review|call|update|reset|add|remove|change|set up|schedule"
           "|fax|get|give|confirm|approve|sign|check|look|help|let")
CLEAR_REQUEST = re.compile(
    rf"(^|[.!?]\s+)(please ({ACTIONS})|(could|can|would) you (please )?({ACTIONS})"
    rf"|i need you to|i would like to request|requesting)", re.I)


def _emails(text, group, source, max_request_words=80, request_within=25):
    """Label emails by what they are for.

    A short email that asks for something in its first lines -> Request.
    Other emails with a clear request are dropped (mixed purpose, or the ask is
    buried at the end where a cut-down sample would lose it).
    Everything else -> Correspondence. Polite wording ("please let me know")
    stays in Correspondence, so it is not learned as a sign of Request.
    """
    text, group = pd.Series(list(text)), pd.Series(list(group))
    clear = text.str.contains(CLEAR_REQUEST)
    opening = text.str.split().str[:request_within].str.join(" ")
    is_request = opening.str.contains(CLEAR_REQUEST) & (text.str.split().str.len() <= max_request_words)
    keep = is_request | ~clear
    return _frame(text=text[keep],
                  label=is_request[keep].map({True: "Request", False: "Correspondence"}),
                  source=source,
                  group_id=(f"{source}_" + is_request.map({True: "req_", False: ""}) + group)[keep],
                  department="General Administration", priority="unknown")


def enron(path, sample=0.04, seed=42):
    parts = [chunk.sample(frac=sample, random_state=seed)
             for chunk in pd.read_csv(path, chunksize=50_000)]
    df = pd.concat(parts, ignore_index=True)
    return _emails(df["message"].map(email_body), df["file"].str.split("/").str[0], "enron")


FOIA_STAMP = re.compile(r"^\s*(UNCLASSIFIED|RELEASE IN|B\d\s*$|Case No\.|Doc No\.)", re.I)
HEADER = re.compile(r"^\s*(From|Sent|To|Cc|Subject|Date)\s*:", re.I)


def clinton_body(raw):
    """First message of a State Department email file: no FOIA stamps, headers or quoted thread."""
    lines = [l for l in raw.splitlines() if not FOIA_STAMP.match(l)]
    # the file starts with a metadata block, then the real email header; the body follows its Subject line
    subjects = [i for i, l in enumerate(lines) if l.strip().lower().startswith("subject:")]
    if not subjects:
        return ""
    start = subjects[1] + 1 if len(subjects) > 1 else subjects[0] + 1
    body = []
    for line in lines[start:]:
        if HEADER.match(line):
            break
        body.append(line.strip())
    return " ".join(l for l in body if l)


QUOTED = re.compile(r"-*\s*[O0]rigina[l|I1]\s*Message.*$", re.I)  # OCR'd scans: "0rigina| Message"
CLINTON_NOISE = re.compile(r"(\*\s*){3,}|Attachments:.*?\.docx?;?", re.I)
SHORT_ORDER = re.compile(r"\b(pls|please)\b", re.I)


def clinton_emails(folder, min_words=30):
    """US State Department emails released under FOIA.

    Only informative emails are kept (memos, readouts, updates). The many
    one-line orders ("Pls print.") are dropped: they are requests in practice,
    but too terse to label reliably.
    """
    texts, subjects = [], []
    for f in sorted(Path(folder).glob("*.txt")):
        raw = f.read_text(encoding="utf-8", errors="replace")
        body = CLINTON_NOISE.sub(" ", QUOTED.sub("", clinton_body(raw)))
        body = re.sub(r"\s+", " ", body).strip()
        if len(body.split()) < min_words or SHORT_ORDER.search(body):
            continue
        subject = re.search(r"^Subject:\s*(.*)$", raw, re.M)
        texts.append(body)
        # one thread = one group, so replies to the same email stay in one split
        subjects.append(re.sub(r"^(re|fw|fwd)\s*:\s*", "", (subject.group(1) if subject else f.stem).strip().lower()))
    return _emails(texts, subjects, "clinton")


def cuad(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))["data"]
    return _frame(text=[d["paragraphs"][0]["context"] for d in data], label="Contract", source="cuad",
                  group_id=["cuad_" + d["title"] for d in data],
                  department="Legal", priority="unknown")


def contracts_syn(path):
    """Machine-generated contracts of many types and jurisdictions. Markdown and model notes removed."""
    df = pd.read_parquet(path)
    text = df["contract_text"].str.replace(r"(?m)\*+|^#+ |^-{3,}$", " ", regex=True)
    # some generations open with a note from the model instead of the contract
    note = text.str[:400].str.contains(r"(?i)clarification|the request|as an ai|i cannot|note:")
    return _frame(text=text[~note], label="Contract", source="contracts_syn",
                  group_id="consyn_" + df["corpus_id"][~note].astype(str),
                  department="Legal", priority="unknown")


def invoice_pdfs(folder):
    """Company Documents invoices, read from the original PDFs (the dataset's CSV is lower-cased)."""
    import fitz

    texts, ids = [], []
    for f in sorted(Path(folder).glob("*.pdf")):
        with fitz.open(f) as doc:
            texts.append(" ".join(page.get_text() for page in doc))
        ids.append("invoice_" + f.stem)
    return _frame(text=texts, label="Invoice", source="company_docs", group_id=ids,
                  department="Finance", priority="unknown")


BITEXT_COMPLAINT = {"complaint", "payment_issue", "registration_problems"}
BITEXT_SKIP = {"review"}  # feedback, neither complaint nor request
PLACEHOLDER = re.compile(r"\{\{[^}]*\}\}")


def bitext(path):
    """Short customer messages. Problem intents -> Complaint, the rest -> Request."""
    df = pd.read_parquet(path, columns=["instruction", "intent"])
    df = df[~df["intent"].isin(BITEXT_SKIP)].reset_index(drop=True)
    text = df["instruction"].str.replace(PLACEHOLDER, "", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
    label = df["intent"].map(lambda i: "Complaint" if i in BITEXT_COMPLAINT else "Request")
    department = df["intent"].map(lambda i: "Finance" if "invoice" in i or "refund" in i or "payment" in i else "Customer Service")
    return _frame(text=text, label=label, source="bitext", group_id="bitext_" + df.index.astype(str),
                  department=department, priority="unknown")


def cover_letters(folder):
    df = pd.concat(pd.read_parquet(f, columns=["Cover Letter"]) for f in sorted(Path(folder).glob("*.parquet")))
    df = df.dropna().reset_index(drop=True)
    return _frame(text=df["Cover Letter"], label="Application", source="cover_letters",
                  group_id="cover_" + df.index.astype(str), department="Human Resources", priority="unknown")


def invoices_ocr(folder):
    """OCR text of invoices and receipts (images are not loaded)."""
    df = pd.concat(pd.read_parquet(f, columns=["id", "raw_data"]) for f in sorted(Path(folder).glob("*.parquet")))
    df = df.reset_index(drop=True)
    words = df["raw_data"].map(lambda r: ast.literal_eval(json.loads(r)["ocr_words"]))
    return _frame(text=words.str.join(" "), label="Invoice", source="invoices_ocr",
                  group_id="invocr_" + df.index.astype(str), department="Finance", priority="unknown")


LOADERS = {
    "bitext": bitext,
    "cover_letters": cover_letters,
    "invoices_ocr": invoices_ocr,
    "resume": resumes,
    "cfpb": cfpb,
    "tickets": tickets,
    "enron": enron,
    "clinton": clinton_emails,
    "cuad": cuad,
    "contracts_syn": contracts_syn,
    "invoices": invoice_pdfs,
}
