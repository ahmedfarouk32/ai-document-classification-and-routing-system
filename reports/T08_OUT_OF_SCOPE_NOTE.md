# T08 - Out-of-scope detection

Code: `src/smartdoc/ood.py` (scorers and `OutOfScopeDetector`), `scripts/eval_ood.py` (comparison),
`scripts/collect_oos_train.py` (training text for the Other class). Results: `reports/T08_ood_results.csv`,
per-document scores `reports/T08_ood_scores.csv`, MLflow experiment `T08-out-of-scope`.
Fitted files for the inference service: `models/ood/` (`other_class.joblib`, `thresholds.json`).

## Chosen method

**"Other class" on the transformer's features**: a logistic regression that separates in-scope from
out-of-scope, trained on the DeBERTa-v3-base features (input of the classification layer) of the
10,500 training pieces plus 3,200 out-of-scope pieces. A document is cut into 60-word pieces like in T07
and the piece scores are averaged. The threshold flags 5% of the in-scope validation pieces.

| Measured on | Result |
|---|---|
| Out-of-scope documents caught (T01: 30 unseen + 6 real-world) | **81%** (29/36, 95% interval 65-90%) |
| False alarms, in-scope documents from new sources (179 unseen + 18 real-world) | **24%** (48/197) |
| False alarms, test set (same sources as training) | 4.8% |

**A flagged document should go to "Needs review", not be rejected.** One in four in-scope documents from
a source the model has never seen is flagged, so a flag means "a person should look", not "this is not a
document we handle".

## Options considered

| Approach | Idea | Needs |
|---|---|---|
| Confidence floor (MSP) | flag when the top class probability is low | nothing extra |
| Energy score | flag when `-logsumexp(logits)` is high; uses the logits before softmax squashes them | nothing extra |
| Mahalanobis distance | flag pieces far from every class centre in feature space (shared covariance) | training features |
| kNN distance | flag pieces far from their 10th nearest training piece (cosine) | training features |
| Other class | learn what out-of-scope text looks like from examples | out-of-scope training text |

All were implemented on the T07 transformer, plus a confidence floor on the T05 baseline for reference.
Thresholds were set the same way for every method (5% of in-scope validation pieces); the out-of-scope
documents were used only to measure.

## Results

| Method | AUROC | Caught (of 36) | False alarms, new sources (of 197) | False alarms, test |
|---|---|---|---|---|
| Confidence floor, TF-IDF (T05) | 0.71 | 44% | 17% | 5.7% |
| Confidence floor | 0.77 | 78% | 39% | 6.2% |
| Mahalanobis | 0.76 | 81% | 45% | 5.3% |
| kNN | 0.78 | 86% | 44% | 6.2% |
| Energy | 0.87 | 83% | 27% | 6.2% |
| **Other class** | **0.89** | **81%** | **24%** | **4.8%** |
| Energy + Other (average of validation percentiles) | 0.90 | 81% | 29% | 5.3% |

AUROC measures how well a method ranks out-of-scope above in-scope, whatever the threshold.

Caught per kind of out-of-scope text, Other class: recipes 10/10, news 8/10, general questions 6/10,
team-written 5/6.

### Training text for the Other class

4,000 pieces from four kinds of text: encyclopedia paragraphs (wikitext-103), biomedical abstracts
(PubMedQA), Python code (HumanEval, MBPP) and poems (merve/poetry). They were chosen to be **different from
the kinds used to measure** (news, recipes, general questions), so the 81% is the catch rate on kinds the
detector never saw. Exceptions: one team-written snippet is code, and the encyclopedia covers every topic,
including sports. The text is cut exactly like the training data (60-word pieces plus short cuts), so text
length is not a giveaway, and wikitext's tokenised spacing ("word , word") was undone for the same reason.
On held-out pieces of those four kinds it catches 99%.

## Why Other class

- Lowest false-alarm rate at the shared threshold rule, on both new sources (24%) and the test set (4.8%),
  and the highest AUROC of the single methods.
- Its false alarms avoid the high-volume classes: 0 on invoices and resumes (Mahalanobis: 16 and 12).
- **It is the only method that can learn.** Adding kinds of out-of-scope text to its training set improves
  it (99% on kinds it was trained on). Energy, MSP and the distances cannot be taught.
- It needs no change to the transformer and trains in seconds on the cached features.

The gap to energy (24% vs 27% false alarms, 0.89 vs 0.87 AUROC) is small, about 5 documents, and both catch
rates have wide intervals on 36 documents. Energy is the fallback: it needs no extra data.

## Why the false-alarm rate is high

On the test set every method flags about 5%, as designed. On in-scope documents from new sources it is
24-45%. These methods detect text that looks **unfamiliar**, and a document from a new source is unfamiliar
even when its type is one we handle.

- Other class: most false alarms come from Ubuntu mailing-list announcements (15/15) and Amazon reviews
  (11/15). Technical announcements look like encyclopedia text.
- Energy: most come from business emails (20/30), the same documents the classifier is unsure about.
- A hand-written invoice email ("Please find attached invoice INV-2231 for 3 laptops, total due USD 4,500")
  is flagged and classified Correspondence: the training invoices are OCR'd tables, not prose.

Even with a threshold picked on the evaluation documents themselves (not allowed, shown only to find the
limit), at 10% false alarms the Other class catches 75% and energy 53%; at 5% false alarms, 64% and 47%.
A lower false-alarm rate always costs catches; better data, not a better threshold, is what moves both.

## What would help next

- **Add the measured kinds to the Other class training set** (news, recipes, questions) for the deployed
  version, once these numbers are frozen. Its catch rate on kinds it has seen is 99%.
- **More variety in the in-scope training data**: invoices written as prose, announcements, short reviews.
  This lowers false alarms for every method.
- **T11** should treat an out-of-scope flag like low confidence: both go to a person.

## Caveats

- 36 out-of-scope and 197 in-scope documents: one document is about 3 points of catch rate and 0.5 points
  of false alarms. Several methods are within noise of each other.
- The thresholds were set on short validation pieces; evaluation scores are averages over the pieces of a
  full document.
- The method was chosen after seeing the evaluation results; there is no second out-of-scope set to
  confirm the choice.
