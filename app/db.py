"""SQLite storage for the demo app: documents and their status history."""
import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path

STORAGE = Path(os.environ.get("SMARTDOC_STORAGE", Path(__file__).resolve().parent / "storage"))  # override for tests
DB_PATH = STORAGE / "smartdoc_app.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    filename    TEXT,
    origin      TEXT,              -- upload | paste | demo
    uploaded_by TEXT,
    created_at  TEXT,
    text        TEXT,
    result      TEXT,              -- pipeline output (JSON)
    status      TEXT,              -- Routed | Needs review | Done
    doc_type    TEXT,              -- final type (model, or reviewer's correction)
    department  TEXT,              -- final department
    corrected   INTEGER DEFAULT 0  -- 1 when a reviewer changed type or department
);
CREATE TABLE IF NOT EXISTS history (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
    at          TEXT,
    status      TEXT,
    by          TEXT,
    note        TEXT
);
"""


def now():
    return datetime.now().isoformat(timespec="seconds")


def connect():
    STORAGE.mkdir(exist_ok=True)
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    return con


def add_history(con, doc_id, status, by, note):
    con.execute("INSERT INTO history (document_id, at, status, by, note) VALUES (?, ?, ?, ?, ?)",
                (doc_id, now(), status, by, note))


def insert_document(con, filename, origin, by, text, result):
    status = "Needs review" if result["needs_review"] else "Routed"
    cur = con.execute(
        "INSERT INTO documents (filename, origin, uploaded_by, created_at, text, result, status, doc_type, department)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (filename, origin, by, now(), text, json.dumps(result), status, result["doc_type"], result["department"]))
    doc_id = cur.lastrowid
    add_history(con, doc_id, "Uploaded", by, filename or "pasted text")
    add_history(con, doc_id, "Classified", "system",
                f"{result['doc_type']} ({result['type_confidence']:.0%})")
    if status == "Routed":
        add_history(con, doc_id, "Routed", "system", f"sent to {result['department']}")
    else:
        add_history(con, doc_id, "Needs review", "system", result["review_reason"].replace("_", " "))
    con.commit()
    return doc_id


def row_to_dict(row, with_text=False):
    d = dict(row)
    d["result"] = json.loads(d["result"])
    if not with_text:
        text = d.pop("text") or ""
        d["preview"] = text[:160]
    return d
