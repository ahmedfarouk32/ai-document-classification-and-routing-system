# SmartDoc: document classification and routing

Classifies a document into one of six types (Application, Complaint, Contract, Correspondence,
Invoice, Request), detects documents that are none of them, routes it to a department, and decides
whether it can be routed automatically or a person must check it. A demo web app puts it all together.


DEMO LINK: https://drive.google.com/file/d/1aRpxzlulbjIn07hlh8wy4Daw07wIVcjJ/view?usp=sharing

## How it fits together

```
document (text, PDF, Word, scan or photo)
   |  src/smartdoc/text_extraction.py   T04: digital text, OCR (RapidOCR) for scans and images
   v
type classifier: DeBERTa-v3-base         T07: notebooks/T07_transformer_base.ipynb -> models/deberta-v3-base
   |  (a full document is read as 60-word pieces, probabilities averaged: src/smartdoc/long_docs.py)
   v
out of scope?                            T08: src/smartdoc/ood.py, scripts/eval_ood.py -> models/ood/
   v
department                               T09: src/smartdoc/routing.py, departments.py,
   |                                          scripts/train_routing.py -> models/routing/
   v
confident enough?                        T11: src/smartdoc/confidence.py, configs/confidence.yaml
   |-- yes -> routed automatically
   `-- no  -> needs review (with the reason)
   +
AI services: summary, sentiment, duplicates, search      ai_services/ (connected by app/services.py)
```

`src/smartdoc/pipeline.py` runs all of it in one call: `Pipeline().analyze(text)`.

## Results

Document type, macro F1 (unseen = 179 documents from 9 sources never used in training):

| Model | Notebook | Test | Unseen |
|---|---|---|---|
| TF-IDF + linear SVC (baseline) | | 0.958 | 0.752 |
| BiLSTM + GloVe | `notebooks/T06_lstm.ipynb` | 0.963 | 0.752 |
| **DeBERTa-v3-base** (used) | `notebooks/T07_transformer_base.ipynb` | **0.984** | **0.934** |
| DeBERTa-v3-large | `notebooks/T07_transformer_large.ipynb` | 0.985 | same errors as base, 2.4x bigger |

- **Out of scope** ("Other class" on DeBERTa features): catches 81% of out-of-scope documents;
  false alarms 4.8% on known sources, 24% on new ones, so a flag sends the document to review.
- **Routing**: Application, Contract, Correspondence and Invoice have a fixed department; Complaints and
  Requests use keyword rules, then a TF-IDF + zero-shot model. Test accuracy 0.964.
- **Review**: temperature scaling + one confidence threshold per type, so that automatic decisions
  are right 95% of the time. On new sources: 69% routed automatically, 97.6% of them right.

## Data

The cleaned data, ready to use (UTF-8 CSV):

| File | Rows | What it is |
|---|---|---|
| `data/processed/train.csv`, `val.csv`, `test.csv` | 10,500 / 2,250 / 2,250 | training data: pieces of at most 60 words |
| `data/external/unseen_test.csv` | 209 | full documents from 9 new sources (incl. 30 out of scope), for testing only |
| `data/external/unseen_departments.csv` | 60 | departments of the unseen Complaints and Requests |
| `data/external/real_world_test.csv` | 24 | short documents written by the team (incl. 6 out of scope) |
| `data/external/oos_train.csv` | 4,000 | out-of-scope text used to train the out-of-scope detector |

Columns of train / val / test:

- `text`: cleaned text (headers, quoted replies and signatures removed, personal data masked). Use for transformers.
- `text_classical`: lower-cased, no punctuation or stopwords, numbers as `num`. Use for TF-IDF and LSTM.
- `label`: document type. `department`: final department; the Complaint and Request departments were
  relabelled by content with one guideline (`configs/routing.yaml`), because the source labels
  (for example support-ticket queues) were close to random.
- `priority`: low / medium / high for support tickets only, `unknown` otherwise.
- `source`, `group_id` (all pieces of one original document share it and stay in one split), `short`, `split`.

No document has pieces in two splits. The T07 notebooks were run on a GPU VM with the same rows
(columns `doc_id, text, label, source, short`).

Sources: resumes and cover letters (Application); support tickets, CFPB complaints and Bitext customer
support (Complaint, Request); Enron and Clinton emails (Correspondence, Request); CUAD and synthetic
contracts (Contract); company invoice PDFs and OCR'd receipts (Invoice).

## Models

The trained models are not in the repository (DeBERTa alone is 715 MB). Download
[smartdoc_models.zip](https://github.com/ahmedfarouk32/ai-document-classification-and-routing-system/releases/download/v1.0/smartdoc_models.zip)
(release [v1.0](https://github.com/ahmedfarouk32/ai-document-classification-and-routing-system/releases/tag/v1.0), about 740 MB)
and unzip it in this folder, so that `models/deberta-v3-base/`, `models/ood/`, `models/routing/`,
`models/confidence/`, `models/baseline_tfidf.joblib` and `models/lstm.pt` exist.

The zero-shot department model (`MoritzLaurer/deberta-v3-base-zeroshot-v2.0`) downloads from
Hugging Face on the first run.

## Demo app

```
pip install -r requirements.txt
python app/main.py          # or double-click run_app.bat; then open http://127.0.0.1:8000
```

The models load in the background (the header shows "loading models", then "models ready").
Choose a role at the top right (or open `/?role=admin`):

- **Employee**: upload a PDF / Word / text file, a scanned PDF or a photo of a page, or paste text, and
  see the result: type, confidence, department, in scope or not, whether a person must check it and why,
  and the AI services (summary, sentiment, near-duplicates). The Search page searches the document archive.
- **Reviewer**: also the review queue and the dashboard. Accept the model's answer or correct the type /
  department; the history keeps every step.
- **Admin**: also loads the team's 24 demo documents, deletes documents, sees the thresholds and routing
  table (Settings) and exports reviewer corrections as CSV.

Files: `app/main.py` (FastAPI, endpoints under `/api`), `app/db.py` (SQLite in `app/storage/`, created on
first run; delete the folder to start empty), `app/static/` (the page).

Text extraction and OCR are T04's (`src/smartdoc/text_extraction.py`, copied unchanged from the extraction
module). The result card shows how the text was read and the OCR quality score.

### AI services

`ai_services/` holds the AI services team's work (see its README): summary, sentiment and duplicates run on
every new document, search has its own page. `app/services.py` connects them when the app starts; if one
fails to load, only its box shows the error.

To connect another service, register a function in `app/services.py`:

```python
from smartdoc.pipeline import register_service

def summarize(text, result):          # result = type, department, ... already decided
    return "first sentence: " + text.split(".")[0]

register_service("summary", summarize)
```

Whatever the function returns (text, number, list or dict) shows in that box for every new document.
If it raises an error, the box shows the error and the rest of the result is not affected.

## Layout

```
app/                     demo website (run_app.bat starts it); services.py connects the AI services
ai_services/             summary, sentiment, duplicates and search (AI services team) and their models
configs/
  routing.yaml           routing table, department guideline, zero-shot descriptions
  confidence.yaml        temperature and thresholds for automatic routing
  data.yaml              data paths used when the dataset was built
data/                    cleaned data (see Data)
notebooks/               T06 LSTM, T07 DeBERTa base and large
scripts/
  eval_ood.py            trains and compares the out-of-scope detectors -> models/ood/
  train_routing.py       trains and compares the routing designs -> models/routing/
src/smartdoc/
  cleaning.py            clean() for transformers, normalize() for TF-IDF / LSTM
  long_docs.py           classify a full document: 60-word pieces, averaged probabilities
  ood.py                 out-of-scope scores and OutOfScopeDetector
  departments.py         department keyword rules and the HR rule
  routing.py             Router: type -> routing table / department
  confidence.py          calibration, per-class thresholds, needs_review()
  pipeline.py            Pipeline.analyze(text): every decision in one call; register_service()
  text_extraction.py     T04 text extraction + OCR
```
