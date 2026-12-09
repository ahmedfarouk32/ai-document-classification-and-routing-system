# T11 - Confidence and human review

Scripts: `scripts/calibrate_confidence.py` (document type), then `scripts/calibrate_departments.py`
(department). Code: `src/smartdoc/confidence.py` (`fit_temperature`, `ece`,
`coverage_curve`, `per_class_thresholds`, `needs_review`). Config: **`configs/confidence.yaml`**.
Chart: **`reports/T11_coverage_accuracy.png`**. MLflow experiment `T11-confidence`. Tests: `tests/test_confidence.py`.

**The rule.** A document is routed without a person only when (1) T08 does not flag it as out of scope,
(2) the calibrated DeBERTa confidence is at least the threshold of its predicted class, and (3) for a Complaint
or Request whose department was chosen by the model, the department confidence is at least 0.573. Everything
else goes to review, with the reason (`out_of_scope`, `low_confidence` or `low_department_confidence`).

```python
from smartdoc.confidence import load_config, needs_review
cfg = load_config()
clf = DocumentClassifier(cfg["model"], temperature=cfg["temperature"])
out = clf.predict(text)
route = Router(clf).route(text)            # T09: department, its confidence, the rule used
review, reason = needs_review(out["label"], out["confidence"], ood_flag, cfg,
                              route["rule"], route["department_confidence"])
```

## 1. Calibration

The model chosen in T10 is DeBERTa-v3-base. Its raw scores are too sure of themselves: on the test set 89% of
its errors come at 0.9 or more, with a median of 0.999.

Method: **temperature scaling**. All piece logits are divided by one number T before the softmax, and then the
piece probabilities are averaged as before. It changes the confidence but never the predicted class, so every
accuracy number from T07 and T10 stays the same. Three candidates:

| Candidate | T | Fitted on |
|---|---|---|
| raw | 1.00 | - |
| **val** | **1.73** | the 2,250 validation pieces (same sources as training) |
| new_sources | 1.99 | the unseen documents; scored leave-one-source-out |

The rule, set before the run: the lowest negative log-likelihood on unseen (out of fold for `new_sources`).
**`val` won** (0.273, against 0.365 raw and 0.284 new_sources).

| Set | Measure | Raw | **Calibrated (T = 1.73)** |
|---|---|---|---|
| Test (2,250) | ECE | 0.014 | **0.004** |
| | Median confidence of the errors | 0.999 | 0.976 |
| | Errors at 0.9 or more | 89% | 72% |
| Unseen (179) | ECE | 0.071 | 0.067 |
| | Negative log-likelihood | 0.365 | 0.273 |
| Real-world (18) | ECE | 0.125 | 0.113 |

ECE = expected calibration error: the average gap between the confidence and the actual share right.
All numbers are in `reports/T11_calibration.csv`.

What this shows:

- **On known sources calibration works.** ECE drops from 0.014 to 0.004.
- **On new sources one temperature cannot fix it** (0.071 to 0.067). The right panel of the chart shows why:
  the model is too unsure in the middle (documents at 50-70% confidence are right 73-82% of the time) and too
  sure at the top (some wrong answers are among its most confident ones). Making the scores softer helps one
  side and hurts the other. Fitting T on the new sources gives the same picture (0.070).
- So calibration alone does not decide who gets reviewed. **The per-class thresholds do the real work.**

## 2. Coverage against accuracy

![coverage vs accuracy](T11_coverage_accuracy.png)

Left panel: documents sorted by confidence, most confident first. Each line shows the share of documents
routed automatically against the accuracy among them, if one threshold were used for every class. On known
sources (blue) accuracy stays above 98% even at full coverage. On new sources (orange) it falls below 95% once
more than about 90% are routed. The dots are the per-class thresholds chosen below.

## 3. Thresholds per class

**Target: the documents routed automatically must be right at least 95% of the time** (`target_accuracy` in
the config). For each predicted class, the threshold is the lowest confidence at which the documents above it
reach the target, but never below 0.5 (the `floor`: below that, the model gives the class less than an even
chance). A class predicted fewer than 10 times gets the threshold computed on all classes together.

Picked on the 179 unseen in-scope documents, because new sources are where the model fails; on known sources
the same thresholds are safe (see the test row below).

| Class | Threshold | Unseen: predicted | Routed automatically | Right among them | Wrong answers of this class |
|---|---|---|---|---|---|
| Application | 0.50 | 29 | 29 | 100% | 0 |
| Complaint | 0.50 | 26 | 26 | 96% | 1 |
| Contract | 0.50 | 30 | 30 | 100% | 0 |
| Correspondence | 0.67 | 31 | 21 | 95% | 4 |
| Invoice | 0.50 | 30 | 29 | 100% | 0 |
| Request | **0.99** | 33 | 1 | 100% | 7 |

These numbers are measured on the same documents the thresholds were picked on, so they are optimistic. The
honest estimate is the leave-one-source-out one: each unseen source is held out in turn, the thresholds are
picked on the others and then applied to it.

| Set | Rule | Routed automatically | Right among them | Errors routed | Errors sent to review |
|---|---|---|---|---|---|
| **Unseen, leave one source out** | **per class** | **69%** (123/179) | **97.6%** | 3 | 9 |
| Unseen, leave one source out | one threshold for all | 97% (173/179) | 93.6% (misses the target) | 11 | 1 |
| Test (known sources) | per class | 83% (1,864/2,250) | 99.1% | 17 | 19 |
| Real-world (18) | per class | 67% (12/18) | 100% | 0 | 2 |

**Per class is better than one threshold.** One threshold, picked the same way, misses the target on sources
it has not seen (93.6%). To reach 95% it has to be set much higher (target 0.97 in
`reports/T11_target_sweep.csv`), and then it routes the same 69% with twice the errors (6 against 3). The
classes are not equally risky. Application, Contract and Invoice are almost never wrong and can go through at
0.5, while Request needs a very high bar.

Both wrong real-world invoices (T10, read as Requests at 1.00 raw confidence) are now sent to review, because
they were predicted as Request.

### The cost: Requests

The Request threshold of 0.99 means that **almost every Request goes to a person**: 1 of 33 on unseen and 2% on
test. The reason is the Complaint/Request overlap found in T10. On new sources, three Complaints predicted as
Request sit among the most confident Requests (0.987-0.988, where most of the right ones also sit). Confidence
cannot separate them, so the only way to reach 95% on Requests is to review them. The threshold is decided at
the third decimal place, so in practice it means "review every Request".

This is a business choice, and the config makes it one line. With the Request target lowered (same data,
`T11_target_sweep.csv` and the table below), more Requests go through, with more Complaints routed as Requests:

| Request target | Request threshold | Unseen Requests automatic | Test Requests automatic |
|---|---|---|---|
| 95% (config) | 0.988 | 3% | 2% |
| 90% | 0.987 | 45% | 87% |
| 85% | 0.58 | 88% | 100% |

Recommendation: keep 95%. A Request asks someone to do something, so a person looks at it anyway, and the cost
of routing a complaint as a request (it waits in the wrong queue) is higher than a quick check.

## 4. The whole flow: T08 + thresholds

On every unseen and real-world document, out-of-scope ones included (`reports/T11_full_flow.csv`,
per document in `T11_full_flow_documents.csv`):

| | Unseen (209) | Real-world (24) |
|---|---|---|
| Routed automatically | **49%** (102) | 46% (11) |
| Right among them | **97.1%** | 91% (10/11) |
| Out-of-scope documents routed automatically | 2 of 30 | 1 of 6 |
| In-scope errors routed automatically | 1 | 0 |
| Sent to review | 107 | 13 |
| of which: in-scope documents flagged by T08 | 45 | 3 |
| of which: out-of-scope documents flagged by T08 | 24 | 5 |
| of which: low confidence (4 of the unseen ones are out of scope) | 38 | 5 |

- The three out-of-scope documents that slipped through are two AG News articles and the team's weather forecast.
  The classifier read all three as Correspondence at 0.98-0.99, and T08 did not flag them.
- **The biggest review cost on new sources is T08, not the thresholds.** 45 of the 107 reviews are in-scope
  documents that T08 flags as unfamiliar (its 24% false alarm rate on new sources, see the T08 note). Only 3 of
  those 45 were actually misclassified. Without T08 the share routed automatically would be much higher, but
  out-of-scope documents would get through. That trade-off belongs to T08's threshold, not to this task.
- On known sources the picture is different: 83% automatic at 99.1%. As the system sees more of its real
  documents, the share of reviews should fall.

## 5. The department step (Complaints and Requests)

Application, Contract, Correspondence and Invoice go to a fixed department, so there is nothing to decide.
For Complaints and Requests the T09 design decides in order: the HR keyword rule, the keyword rules (when one
department leads by 2 keywords or more), and otherwise the average of the TF-IDF and zero-shot probabilities.
The rules have no score, so only the model step gets a threshold.

Measured with the true document type, so the type step's errors are not counted twice. That is why unseen
shows 0.700 here and 0.683 in the T09 note, which uses the predicted type.

**Threshold: 0.573**, picked like the type thresholds (target 95%, floor 0.5) but **on validation**, not on
unseen. The validation department labels come from the written relabelling rules. The unseen ones were
proposed automatically from the guideline in `configs/routing.yaml` and **no person has reviewed them** (the team decided not to, for lack of time), so they are
only used to report.

| Set | Documents | Right without review | Routed automatically | Right among them |
|---|---|---|---|---|
| Validation | 750 | 91.2% | 77% | 95.8% |
| Test | 750 | 90.7% | 80% | 96.2% |
| Unseen (labels not reviewed) | 60 | 70.0% | 67% | **75.0%** |
| Real-world | 6 | 83.3% | 83% | 80% (4/5) |

Accuracy per rule (`reports/T11_departments_by_rule.csv`): the keyword rules are right 98-100% of the time on
validation and test and 6/7 on unseen. The model step is right 88-89% on validation and test and 68% on unseen.

- **On known sources the threshold works**: about 80% of Complaints and Requests get their department without a
  person, and 96% of those are right.
- **On new sources it does not reach the target**: 75% right. The department confidence separates right from
  wrong only weakly there. To reach 95% on unseen, only the top 10% of model-routed documents could go through
  (`reports/T11_departments_coverage.csv`). The largest group of misses (7 of 18) is business emails sent to IT instead of
  General Administration, the source memorisation described in T09.
- **In the whole flow the damage is small**, because the type thresholds already send almost every Request and
  many new-source documents to review. Of the 60 unseen Complaints and Requests, 11 pass every check (type,
  T08, department), and 8 of those 11 are fully right (type and department). Two of the three misses are
  banking complaints where the boundary between Finance and Customer Service is itself unclear.

## Limits

- The thresholds come from 179 documents from 9 sources, with about 30 per class. One more error in a class
  can move its threshold a lot. The leave-one-source-out numbers show how much they carry over to new sources,
  and they are the numbers to quote.
- The unseen set was also used in T10 to compare models (not to train them). The thresholds were picked on it
  because it is the only data from new sources. After launch they should be picked again on real documents,
  using the reviewers' decisions as labels.
- The department threshold is picked on in-domain data, and on new sources it gives 75%, not 95%. Its unseen
  numbers rest on department labels that one reader proposed and no person reviewed.
- Unseen has no out-of-scope text in the style of business documents. The 2 + 1 slips suggest news-like and
  report-like text is the weak spot.

## For the team

- **T19/T20:** load `configs/confidence.yaml`, build the classifier with its `temperature`, and call
  `needs_review` with the T08 flag and the Router's `rule` and `department_confidence`. Return the reason, so
  the reviewer sees why the document is in the queue. Run `calibrate_departments.py` after
  `calibrate_confidence.py`: the first adds the department block to the config, and the second keeps it.
- **T22/T23:** the review queue should expect about half of the documents from new sources at the start
  (49% automatic on unseen), and almost all Requests.
