# T05 baseline, retrained on the current dataset

Script: `scripts/train_baseline.py`. Model: `models/baseline_tfidf.joblib`, registered in the shared
MLflow (`mlflow.db`) as `SmartDoc-DocumentType-Baseline` v1, experiment `T05-baseline-retrained`.
Predictions with per-class probabilities: `reports/T05_retrained_test_predictions.csv` and
`reports/T05_retrained_unseen_predictions.csv`.

## Why it was retrained

The original T05 (team folder `data_and_text_extraction_module/.../document-classifier`,
`reports/T05_CLASSICAL_BASELINE_NOTE.md`) was trained on an older dataset of 760 training documents.
Loaded as it is and scored on today's data it gets **0.62 macro F1 on the test set** and 0.58 on the
unseen sources, so its 0.99 cannot be compared with the LSTM or the transformer. The original files
were not changed.

## What was kept and what changed

Kept from T05: TF-IDF word 1-2 grams, `sublinear_tf`, 25,000 features, `min_df=2`, and the same three
classifiers with the same settings (Logistic Regression C=2, Linear SVC C=1, Complement NB alpha=0.1).

Changed: the data (`data/processed`, 10,500 train / 2,250 val / 2,250 test), input column
`text_classical` (`normalize()` in `src/smartdoc/cleaning.py`).

## Results

Validation (2,250 documents):

| Classifier | Val macro F1 |
|---|---|
| **Linear SVC** | **0.963** |
| Logistic Regression | 0.959 |
| Complement Naive Bayes | 0.958 |

Linear SVC is best on validation. It has no `predict_proba`, and T08 and T11 need probabilities
(the reason the original T05 picked Logistic Regression), so it is wrapped in 5-fold sigmoid
calibration (`CalibratedClassifierCV`). Calibrated, it scores 0.961 on validation.

Final model (calibrated Linear SVC):

| Set | Macro F1 |
|---|---|
| Validation | 0.961 |
| Test | 0.958 |
| Unseen sources, first 60 words (same input as T06 and the T07 notebook) | 0.763 |
| Unseen sources, full text | 0.751 |

Per class on test: Application 0.980, Complaint 0.943, Contract 0.983, Correspondence 0.919,
Invoice 0.984, Request 0.941.

TF-IDF does not gain from the full text (0.763 vs 0.751, within noise), unlike the transformer
(0.883 to 0.934). A bag of words gets diluted by long documents, while the transformer reads each
60-word piece and averages.
