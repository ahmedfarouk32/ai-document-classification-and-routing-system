# SmartDoc: document type classification

Classifies a document into one of six types (Application, Complaint, Contract,
Correspondence, Invoice, Request) and routes it to a department.

## How it fits together

```
raw sources (data/raw + team folder)
   |  scripts/build_dataset.py (+ check_data.py)
   v
data/processed/  train / val / test (60-word pieces)        data/external/  unseen_test, real_world_test
   |                                                              |  (never trained on: used to test)
   |  T05 scripts/train_baseline.py      -> models/baseline_tfidf.joblib
   |  T06 notebooks/T06_lstm.ipynb       -> models/lstm.pt
   |  T07 notebooks/T07_transformer_base.ipynb (GPU VM, inputs from data/kaggle/)
   |                                     -> models/deberta-v3-base   <- the model the system uses
   v
document type  (src/smartdoc/long_docs.py reads a full document as 60-word pieces)
   |  T08 scripts/eval_ood.py            -> models/ood/          "is this one of our documents?"
   |  T09 scripts/train_routing.py       -> models/routing/      "which department?"
   |  T10 scripts/evaluate_models.py     -> reports/T10_*        compares T05/T06/T07, picks DeBERTa
   |  T11 scripts/calibrate_confidence.py, calibrate_departments.py
   |                                     -> configs/confidence.yaml   "route alone or send to a person?"
   v
one document -> type + department + needs_review (reason)
```

Each task has one note in `reports/` that explains the choices and the numbers:

| Task | Note | Made by | Main outputs |
|---|---|---|---|
| T05 baseline (retrained) | `T05_RETRAINED_NOTE.md` | `scripts/train_baseline.py` | `models/baseline_tfidf.joblib`, `reports/T05_*.csv` |
| T06 LSTM | `T06_LSTM_NOTE.md` | `notebooks/T06_lstm.ipynb` (first version: `notebooks/old/`) | `models/lstm.pt` |
| T07 transformer | `T07_TRANSFORMER_NOTE.md` | `notebooks/T07_transformer_base.ipynb`, `_large.ipynb`, `scripts/eval_long_docs.py` | `models/deberta-v3-base`, `models/deberta-v3-large`, `reports/T07_*.csv` |
| T08 out of scope | `T08_OUT_OF_SCOPE_NOTE.md` | `scripts/collect_oos_train.py`, `scripts/eval_ood.py` | `models/ood/`, `data/external/oos_train.csv`, `reports/T08_*.csv` |
| T09 department routing | `T09_ROUTING_NOTE.md` | `scripts/relabel_departments.py`, `scripts/train_routing.py` | `data/labels/`, `models/routing/`, `configs/routing.yaml`, `reports/T09_*` |
| T10 comparison and errors | `T10_EVALUATION_NOTE.md` | `scripts/evaluate_models.py`, `scripts/measure_latency.py` | `reports/T10_*.csv` (`T10_error_causes.csv` is written by hand) |
| T11 confidence and review | `T11_CONFIDENCE_NOTE.md` | `scripts/calibrate_confidence.py`, then `scripts/calibrate_departments.py` | `configs/confidence.yaml`, `reports/T11_*` |

All runs are logged in `mlflow.db` (one experiment per task; artifacts in `notebooks/mlruns/`).
Open it with `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Models

The trained models are not in the repository (DeBERTa alone is 715 MB; GitHub refuses files over 100 MB).
Download `smartdoc_models.zip` (about 740 MB) from the link below and unzip it in this folder, so that `models/deberta-v3-base/`,
`models/ood/`, `models/routing/`, `models/confidence/`, `models/baseline_tfidf.joblib` and `models/lstm.pt` exist.

Download: [smartdoc_models.zip](https://github.com/ahmedfarouk32/ai-document-classification-and-routing-system/releases/download/v1.0/smartdoc_models.zip) (release [v1.0](https://github.com/ahmedfarouk32/ai-document-classification-and-routing-system/releases/tag/v1.0))

The zero-shot department model (`MoritzLaurer/deberta-v3-base-zeroshot-v2.0`) downloads from Hugging Face
on the first run. `models/deberta-v3-large/` is only needed to repeat the base-vs-large comparison.

## Demo app

```
cd smartdoc
python app/main.py          # or double-click run_app.bat; then open http://127.0.0.1:8000
```

The models load in the background (the header shows "loading models", then "models ready").
Choose a role at the top right (or open `/?role=admin`):

- **Employee**: upload a PDF / Word / text file or paste text, and see the result card
  (type, confidence, department, in scope or not, and whether a person must check it and why).
- **Reviewer**: also the review queue (least confident first) and the dashboard. On a document:
  accept the model's answer or correct the type / department; the history keeps every step.
  For a document flagged out of scope, accepting means "out of scope, not routed"; "Out of scope" is also
  in the type list, for one the check missed.
- **Admin**: also loads the team's 24 demo documents (Upload page), deletes documents, sees the
  thresholds and routing table (Settings) and exports reviewer corrections as CSV.

Files: `app/main.py` (FastAPI, all endpoints under `/api`), `app/db.py` (SQLite in `app/storage/`,
created on first run; delete the folder to start empty), `app/static/` (the page).
Everything the models decide comes from one call: `smartdoc.pipeline.Pipeline().analyze(text)`.

Not in the demo: logins (the role is a menu), OCR for scanned files and images, editing thresholds
from the page (edit `configs/confidence.yaml`).

### Adding an AI service (summary, sentiment, priority, duplicates, explanation)

The result card already has a box for each, showing "not connected yet". To connect one, register a
function before the app starts, for example at the end of `app/main.py`'s imports:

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
configs/
  data.yaml              paths to the raw data and build settings
  routing.yaml           routing table, department guideline, zero-shot descriptions (T09)
  confidence.yaml        temperature and thresholds for automatic routing (T11)
data/
  raw/                   Hugging Face downloads (big raw files stay in the team folder)
  processed/             train / val / test, report.json, embeddings.npz (generated)
  external/              unseen_test.csv (209 docs from new sources), real_world_test.csv (24 team docs),
                         unseen_departments.csv (T09), oos_train.csv (T08), unseen_files/ (source files)
  kaggle/                the inputs uploaded for the T07 GPU run (scripts/prepare_kaggle_data.py);
                         its unseen_test.csv keeps only the first 60 words of each document
  labels/                department labels relabelled by content (T09)
app/                     demo website: main.py (API), db.py (SQLite), static/ (page); run_app.bat starts it
models/
  deberta-v3-base/       T07 model, used by the system
  deberta-v3-large/      T07 large model, kept for the comparison only
  baseline_tfidf.joblib  T05     lstm.pt  T06
  ood/                   T08 detector, thresholds and cached training features
  routing/               T09 department models and design.json
  confidence/            T11 cached piece logits
notebooks/               T06 and T07 notebooks; mlruns/ = MLflow artifacts
reports/                 one note per task (*_NOTE.md) and its result files (prefixed by task)
scripts/                 one script per step (see the table above)
  build_dataset.py, check_data.py, download_sources.py, collect_unseen_test.py, prepare_kaggle_data.py
src/smartdoc/
  sources.py             one loader per raw dataset
  cleaning.py            clean() for transformers, normalize() for TF-IDF / LSTM
  dataset.py             chunking, balancing, group split, leakage and format checks
  long_docs.py           classify a full document: 60-word pieces, averaged probabilities (T07)
  ood.py                 out-of-scope scores and OutOfScopeDetector (T08)
  departments.py         department keyword rules and the HR rule (T09)
  routing.py             Router: type -> routing table / department (T09)
  evaluation.py          shared metrics, bootstrap intervals, one interface for the three models (T10)
  confidence.py          calibration, coverage, per-class thresholds, needs_review() (T11)
  pipeline.py            Pipeline.analyze(text): every decision in one call; register_service() for AI services
tests/                   python -m unittest discover -s tests
```

## Build the data

```
pip install -r requirements.txt
python scripts/download_sources.py      # Hugging Face sources -> data/raw
python scripts/build_dataset.py
python scripts/check_data.py --embeddings
python -m unittest discover -s tests
```

Big raw files stay in the team folder (`{team}` in `configs/data.yaml`);
the Hugging Face downloads are in `data/raw` (`{local}`).
A source whose file is missing is skipped with a message.

## Sources

| Type | Source | Notes |
|---|---|---|
| Application | Resume dataset (Kaggle: snehaanbhawal/resume-dataset) | |
| Application | Cover letters (HF: ShashiVish/cover-letter-dataset) | in `data/raw/cover_letters` |
| Complaint | Support tickets, type `Incident` (Kaggle/HF: tobiasbueck) | same source as Request on purpose |
| Complaint | CFPB complaints (Kaggle: kaggle/us-consumer-finance-complaints) | optional, put `consumer_complaints.csv` in `complaints/` |
| Request | Support tickets, type `Request` | |
| Complaint, Request | Bitext customer support (HF: bitext/Bitext-customer-support-llm-chatbot-training-dataset) | short messages; problem intents are Complaint, `review` is left out |
| Correspondence | Enron emails, 4% sample | headers and quoted replies removed |
| Request | Enron emails that clearly ask for something, up to 80 words | longer ones with a clear request are dropped |
| Contract | CUAD v1 | |
| Invoice | Company Documents, original invoice PDFs | the dataset's CSV is lower-cased, so not used |
| Invoice | Invoices and receipts OCR (HF: mychen76/invoices-and-receipts_ocr_v1) | OCR words only |

Tickets of type `Problem` and `Change` are left out: their labels are mixed.
The pre-processed Kaggle complaints file is not used: it has no case,
punctuation or stopwords, so a model can recognise it by format alone.

40% of samples are cut to 8-30 words in every class, so a short text is not a
hint for Complaint or Request (the Bitext messages are short).

## Columns

`doc_id, text, label, source, group_id, department, priority, text_classical, split`

- `text`: light cleaning, case and punctuation kept. Use for transformers.
- `text_classical`: lower-cased, no punctuation or stopwords, numbers as `num`. Use for TF-IDF and LSTM.
- `group_id`: the original document. All pieces of one document are in the same split.

## Checks in report.json

- `leakage`: documents or texts shared between splits. The build stops if it is not 0.
- `format_bias`: accuracy of a model that sees only format (length, case, digits,
  punctuation), never the words. The closer to `chance`, the better.

## Evaluation on unseen sources

`unseen_test.csv` is the main external test. Every class comes from public sources that
are not in the training data, sampled at random with a fixed seed:

| Type | Sources |
|---|---|
| Application | English resume PDFs (d4rk3r/resumes-raw-pdf), cover letters (Bharath1121/coverLetters) |
| Complaint | Amazon 1-star reviews, Banking77 problem statements (questions excluded) |
| Request | Banking77 requests, business emails asking for a meeting, training or a service |
| Correspondence | business emails (updates, follow-ups, invitations), Ubuntu announcements |
| Invoice | invoice PDFs from drew-ipp/invoice-extraction-benchmark (text layer only) |
| Contract | SEC material contracts filed 2022 or later (CUAD is older) |
| OutOfScope | AG News, recipes, CLINC out-of-scope queries |

The business emails are machine-generated. Do not change the training data based on
errors in this set: once tuned on, it stops measuring generalisation.

## Data checks (before training)

`scripts/check_data.py` probes the training data with two fast models and writes to `reports/`:

- `leave_one_source_out_*.csv`: drop one source from every class, train on the rest, test on it.
  Low accuracy means a class leans on that source's style.
- `suspect_labels.csv`: samples whose label gets an out-of-fold probability under 0.1, for a manual look.

The `embed` probe (frozen bge-small encoder + logistic regression) is a cheap preview of a
fine-tuned transformer. The first run computes embeddings on the CPU (about 12 minutes),
later runs reuse `data/processed/embeddings.npz`.
