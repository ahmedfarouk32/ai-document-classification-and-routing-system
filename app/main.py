"""SmartDoc demo app: FastAPI backend + a single-page frontend (app/static).

    cd smartdoc
    python app/main.py            # http://127.0.0.1:8000

The models load in the background when the server starts (about 20-30 s); the page shows
"loading models" until they are ready.
"""
import csv
import io
import re
import sys
import tempfile
import threading
from collections import Counter
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(APP_DIR))
import db  # noqa: E402
import services  # noqa: E402
from smartdoc.confidence import load_config as load_confidence  # noqa: E402
from smartdoc.pipeline import PLANNED_SERVICES  # noqa: E402
from smartdoc.routing import load_config as load_routing  # noqa: E402
from smartdoc.text_extraction import IMAGE_EXTS, ExtractionError, extract_document  # noqa: E402

app = FastAPI(title="SmartDoc demo")
con = db.connect()
lock = threading.Lock()          # one analysis at a time (one GPU/CPU model in memory)
state = {"pipeline": None, "error": None}
OUT_OF_SCOPE, NOT_ROUTED = "Out of scope", "Not routed"   # reviewer's answer for none of our types


def load_pipeline():
    try:
        from smartdoc.pipeline import Pipeline
        pipeline = Pipeline(ROOT)
        services.connect_all()          # team's AI services (ai_services/), before the first document
        state["pipeline"] = pipeline
    except Exception as e:  # shown on the page
        state["error"] = repr(e)


@app.on_event("startup")
def startup():
    threading.Thread(target=load_pipeline, daemon=True).start()


def analyze(text):
    if state["pipeline"] is None:
        raise HTTPException(503, state["error"] or "Models are still loading, try again in a few seconds.")
    with lock:
        return state["pipeline"].analyze(text)


# ---------- text extraction ----------
# .txt, .pdf, .docx and images go through T04's extractor (src/smartdoc/text_extraction.py):
# digital text first, RapidOCR (denoise + deskew) for scanned pages and images.
T04_EXTS = {".txt", ".pdf", ".docx"} | IMAGE_EXTS
DIGITAL = {"method": "digital_text", "ocr_used": False, "ocr_quality_score": 1.0, "pages": 1}


def extract_text(name, data):
    """Return (text, extraction info)."""
    ext = Path(name).suffix.lower()
    if ext in (".md", ".csv", ".eml", ".json", ".html", ".htm"):
        text = data.decode("utf-8", errors="ignore")
        return (re.sub(r"<[^>]+>", " ", text) if ext in (".html", ".htm") else text), dict(DIGITAL)
    if ext not in T04_EXTS:
        raise HTTPException(415, f"Unsupported file type: {ext or 'no extension'}")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / (Path(name).name or f"upload{ext}")
        path.write_bytes(data)
        try:
            out = extract_document(path)
        except ExtractionError as e:
            raise HTTPException(422, str(e))
    text = out.pop("text")
    return text, out


# ---------- API ----------

@app.get("/api/health")
def health():
    return {"ready": state["pipeline"] is not None, "error": state["error"], "services": services.status}


@app.get("/api/search")
def search(q: str, k: int = 5):
    if not q.strip():
        raise HTTPException(400, "Type something to search for.")
    try:
        return {"results": services.search(q, top_k=max(1, min(k, 20))), "archive_size": services._search.get("size")}
    except RuntimeError as e:
        raise HTTPException(503, str(e))


@app.get("/api/meta")
def meta():
    conf, routing = load_confidence(), load_routing()
    return {"types": sorted(conf["thresholds"]), "departments": routing["departments"],
            "fixed_routes": routing["fixed"], "content_routed": routing["content_routed"],
            "thresholds": conf["thresholds"], "department_threshold": conf.get("department", {}).get("threshold"),
            "temperature": conf["temperature"], "target_accuracy": conf["target_accuracy"],
            "out_of_scope": OUT_OF_SCOPE, "not_routed": NOT_ROUTED,
            "services": PLANNED_SERVICES}


@app.post("/api/documents")
async def create_document(file: UploadFile | None = File(None), text: str = Form(""), user: str = Form("employee")):
    if file is not None and file.filename:
        content, extraction = await run_in_threadpool(extract_text, file.filename, await file.read())
        name, origin = file.filename, "upload"
    elif text.strip():
        content, name, origin, extraction = text, None, "paste", dict(DIGITAL, method="pasted_text")
    else:
        raise HTTPException(400, "Send a file or some text.")
    if len(content.split()) < 3:
        raise HTTPException(422, "The document has almost no text.")
    result = await run_in_threadpool(analyze, content)
    result["extraction"] = extraction
    doc_id = db.insert_document(con, name, origin, user, content, result)
    return get_document(doc_id)


@app.post("/api/demo/load")
def load_demo(user: str = Form("admin")):
    """Add the team's 24 real-world test documents (once)."""
    import pandas as pd
    if con.execute("SELECT COUNT(*) FROM documents WHERE origin = 'demo'").fetchone()[0]:
        return {"added": 0, "message": "Demo documents are already loaded."}
    df = pd.read_csv(ROOT / "data" / "external" / "real_world_test.csv")
    for _, r in df.iterrows():
        db.insert_document(con, f"demo_{r['doc_id']:02d}_{r['label'].lower()}.txt", "demo", user,
                           r["text"], analyze(r["text"]))
    return {"added": len(df)}


@app.get("/api/documents")
def list_documents(status: str = "", doc_type: str = "", department: str = "", q: str = ""):
    sql, args = "SELECT * FROM documents WHERE 1=1", []
    for col, val in [("status", status), ("doc_type", doc_type), ("department", department)]:
        if val:
            sql += f" AND {col} = ?"
            args.append(val)
    if q:
        sql += " AND (text LIKE ? OR filename LIKE ?)"
        args += [f"%{q}%", f"%{q}%"]
    rows = con.execute(sql + " ORDER BY id DESC", args).fetchall()
    return [db.row_to_dict(r) for r in rows]


@app.get("/api/documents/{doc_id}")
def get_document(doc_id: int):
    row = con.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Document not found")
    d = db.row_to_dict(row, with_text=True)
    d["history"] = [dict(h) for h in con.execute(
        "SELECT at, status, by, note FROM history WHERE document_id = ? ORDER BY id", (doc_id,))]
    return d


class Review(BaseModel):
    action: str                 # accept | correct
    doc_type: str | None = None
    department: str | None = None
    by: str = "reviewer"
    note: str = ""


def model_answer(result):
    """What the model said: an out-of-scope flag means 'none of our types, send nowhere'."""
    if result["out_of_scope"]:
        return OUT_OF_SCOPE, NOT_ROUTED
    return result["doc_type"], result["department"]


@app.post("/api/documents/{doc_id}/review")
def review_document(doc_id: int, r: Review):
    """action: accept (the model's answer; for a flagged document that means out of scope),
    correct (doc_type + department; doc_type "Out of scope" means not routed)."""
    doc = get_document(doc_id)
    if r.action == "accept":
        new_type, new_dept = model_answer(doc["result"])
    elif r.action == "correct":
        new_type = r.doc_type or doc["result"]["doc_type"]
        if new_type == OUT_OF_SCOPE:
            new_dept = NOT_ROUTED
        else:
            fixed = load_routing()["fixed"].get(new_type)               # the routing table wins
            new_dept = fixed or r.department or doc["result"]["department"]
            if new_dept == NOT_ROUTED:
                raise HTTPException(422, f"Choose a department for a {new_type}.")
    else:
        raise HTTPException(400, "action must be accept or correct")
    changed = (new_type, new_dept) != model_answer(doc["result"])
    con.execute("UPDATE documents SET status = 'Done', doc_type = ?, department = ?, corrected = ? WHERE id = ?",
                (new_type, new_dept, int(changed), doc_id))
    if new_type == OUT_OF_SCOPE:
        note = "marked out of scope, not routed" + (" (the model had given it one of our types)" if changed else "")
    elif changed:
        note = f"corrected to {new_type} / {new_dept}"
    else:
        note = f"accepted the model's answer: {new_type} / {new_dept}"
    db.add_history(con, doc_id, "Done", r.by, note + (f" - {r.note}" if r.note else ""))
    con.commit()
    return get_document(doc_id)


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: int):
    con.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    con.commit()
    return {"deleted": doc_id}


@app.get("/api/stats")
def stats():
    rows = [db.row_to_dict(r) for r in con.execute("SELECT * FROM documents")]
    n = len(rows)
    auto = sum(1 for d in rows if not d["result"]["needs_review"])
    reviewed = [d for d in rows if d["status"] == "Done"]
    confs = sorted(d["result"]["type_confidence"] for d in rows)
    buckets = Counter(min(int(c * 10), 9) for c in confs)
    return {
        "total": n,
        "auto_routed": auto,
        "auto_rate": auto / n if n else 0,
        "by_status": Counter(d["status"] for d in rows),
        "by_type": Counter(d["doc_type"] for d in rows),
        # only documents that were actually sent somewhere
        "by_department": Counter(d["department"] for d in rows
                                 if d["status"] != "Needs review" and d["department"] != NOT_ROUTED),
        "review_reasons": Counter(d["result"]["review_reason"] for d in rows if d["result"]["needs_review"]),
        "reviewed": len(reviewed),
        "corrected": sum(d["corrected"] for d in reviewed),
        "confidence_buckets": {f"{b * 10}-{b * 10 + 10}%": buckets.get(b, 0) for b in range(10)},
        "median_confidence": confs[n // 2] if n else None,
    }


@app.get("/api/export/corrections.csv")
def export_corrections():
    """Reviewer corrections as new training rows (for a later retraining step)."""
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["document_id", "text", "model_type", "model_department", "label", "department"])
    for r in con.execute("SELECT * FROM documents WHERE corrected = 1"):
        d = db.row_to_dict(r, with_text=True)
        w.writerow([d["id"], d["text"], *model_answer(d["result"]),
                    d["doc_type"], d["department"]])
    out.seek(0)
    return StreamingResponse(iter([out.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=corrections.csv"})


app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(APP_DIR / "static" / "index.html")


if __name__ == "__main__":
    import uvicorn
    import os
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("SMARTDOC_PORT", 8000)))
