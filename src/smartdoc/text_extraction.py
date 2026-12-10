# Text extraction and OCR, from T04 (data_and_text_extraction_module, document-classifier/src/text_extraction.py).
# Copied unchanged so the app reads scanned PDFs and images exactly as T04 measured (RapidOCR + denoise + deskew).
"""Extract text from digital documents (.txt, .pdf, .docx) and images,
with automatic OCR fallback (RapidOCR + OpenCV preprocessing) for scanned pages.
"""
from pathlib import Path
import unicodedata

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
MIN_DIGITAL_CHARS_PER_PAGE = 20
_OCR_ENGINE = None


class ExtractionError(Exception):
    """Raised when text cannot be extracted from a file."""


def _get_ocr_engine():
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from rapidocr import RapidOCR
        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


# ---------- image preprocessing (T04) ----------
def denoise_image(gray):
    import cv2
    return cv2.fastNlMeansDenoising(gray, None, h=8, templateWindowSize=7, searchWindowSize=21)


def deskew_image(gray):
    import cv2
    import numpy as np
    _, th_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = th_inv.shape
    scale = 400.0 / max(w, 1)
    small = cv2.resize(th_inv, (400, max(1, int(h * scale))))
    sh, sw = small.shape
    best_angle, best_score = 0.0, -1.0
    for ang in np.arange(-5.0, 5.25, 0.25):
        M = cv2.getRotationMatrix2D((sw / 2, sh / 2), ang, 1.0)
        rot = cv2.warpAffine(small, M, (sw, sh), borderValue=0)
        score = float(np.var(rot.sum(axis=1)))
        if score > best_score:
            best_score, best_angle = score, float(ang)
    M_full = cv2.getRotationMatrix2D((w / 2, h / 2), best_angle, 1.0)
    return cv2.warpAffine(gray, M_full, (w, h), borderValue=255)


def binarize_image(gray):
    import cv2
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def preprocess_image(img_bgr, apply_binarize: bool = False):
    """Apply T04 fixes: grayscale -> denoise -> deskew -> (optional) binarize."""
    import cv2
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    cleaned = deskew_image(denoise_image(gray))
    return binarize_image(cleaned) if apply_binarize else cleaned


def _run_ocr_on_array(img_bgr):
    """Run RapidOCR on an image array and return (text, quality_score in [0, 1])."""
    prep = preprocess_image(img_bgr, apply_binarize=False)
    res = _get_ocr_engine()(prep)
    txts = list(res.txts) if hasattr(res, "txts") and res.txts else []
    scores = list(res.scores) if hasattr(res, "scores") and res.scores else []
    text = " ".join(txts).strip()
    if not text:
        return "", 0.0
    conf = sum(scores) / len(scores) if scores else 0.5
    printable = sum(1 for c in text if c.isalnum() or c.isspace() or c in ".,:-/$%@()#'\"") / max(len(text), 1)
    quality = round(max(0.0, min(1.0, 0.7 * float(conf) + 0.3 * float(printable))), 3)
    return text, quality


# ---------- file readers ----------
def _read_txt(path: Path) -> dict:
    for enc in ("utf-8", "utf-8-sig", "cp1256", "latin-1"):
        try:
            txt = path.read_text(encoding=enc)
            return {"text": txt, "ocr_used": False, "ocr_quality_score": 1.0, "pages": 1, "method": "digital_txt"}
        except UnicodeDecodeError:
            continue
    raise ExtractionError(f"Cannot decode {path.name}")


def _read_docx(path: Path) -> dict:
    try:
        import docx
    except ImportError as e:
        raise ExtractionError("Install python-docx to read DOCX files") from e
    doc = docx.Document(str(path))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for tbl in doc.tables:
        for row in tbl.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return {"text": "\n".join(parts), "ocr_used": False, "ocr_quality_score": 1.0, "pages": 1, "method": "digital_docx"}


def _read_pdf(path: Path) -> dict:
    try:
        import fitz
        import cv2
        import numpy as np
    except ImportError as e:
        raise ExtractionError("Install pymupdf and opencv-python-headless to read PDF files") from e

    doc = fitz.open(str(path))
    page_texts, page_scores = [], []
    ocr_pages = 0

    for page in doc:
        txt = unicodedata.normalize("NFKC", page.get_text("text") or "").strip()
        if len(txt) >= MIN_DIGITAL_CHARS_PER_PAGE:
            page_texts.append(txt)
            page_scores.append(1.0)
        else:
            pix = page.get_pixmap(dpi=150)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            img_bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
            ocr_txt, q = _run_ocr_on_array(img_bgr)
            page_texts.append(ocr_txt)
            page_scores.append(q)
            ocr_pages += 1

    full_text = "\n".join(t for t in page_texts if t).strip()
    if not full_text:
        raise ExtractionError(f"{path.name} produced no text from digital or OCR extraction")
    avg_score = round(sum(page_scores) / max(len(page_scores), 1), 3)
    method = "hybrid_pdf_ocr" if (0 < ocr_pages < len(doc)) else ("pdf_ocr" if ocr_pages == len(doc) else "digital_pdf")
    return {
        "text": full_text,
        "ocr_used": ocr_pages > 0,
        "ocr_quality_score": avg_score,
        "pages": len(doc),
        "method": method,
    }


def _read_image(path: Path) -> dict:
    try:
        import cv2
    except ImportError as e:
        raise ExtractionError("Install opencv-python-headless to read image files") from e
    img = cv2.imread(str(path))
    if img is None:
        raise ExtractionError(f"Cannot read image {path.name}")
    txt, q = _run_ocr_on_array(img)
    if not txt:
        raise ExtractionError(f"OCR found no text in {path.name}")
    return {"text": txt, "ocr_used": True, "ocr_quality_score": q, "pages": 1, "method": "image_ocr"}


READERS = {".txt": _read_txt, ".pdf": _read_pdf, ".docx": _read_docx, **{ext: _read_image for ext in IMAGE_EXTS}}


def extract_document(file_path) -> dict:
    """Extract text + metadata ({text, ocr_used, ocr_quality_score, pages, method})."""
    path = Path(file_path)
    if not path.is_file():
        raise ExtractionError(f"File not found: {path}")
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        raise ExtractionError(f"Unsupported file type: {path.suffix}")
    return reader(path)


def extract_text(file_path) -> str:
    """Return plain extracted text of a supported file or raise ExtractionError."""
    return extract_document(file_path)["text"]


def extract_folder(folder):
    """Extract every supported file in a folder. Returns (results, errors)."""
    results, errors = {}, {}
    for p in sorted(Path(folder).iterdir()):
        if p.suffix.lower() in READERS:
            try:
                results[p.name] = extract_text(p)
            except ExtractionError as e:
                errors[p.name] = str(e)
    return results, errors
