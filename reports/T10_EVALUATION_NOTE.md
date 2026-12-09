# T10 - Model comparison and error analysis

Scripts: `scripts/evaluate_models.py` (metrics, comparison, error table) and `scripts/measure_latency.py`
(CPU time). Shared code: `src/smartdoc/evaluation.py` (`evaluate`, `bootstrap_ci`, `paired_bootstrap`,
`doc_proba`, one adapter per model). MLflow experiment `T10-model-comparison`. Tests: `tests/test_evaluation.py`.

**Final choice: DeBERTa-v3-base (T07), reading the full document in 60-word pieces with the piece
probabilities averaged.** It is the best model on every set, and the gap is largest where it matters:
documents from sources the models never saw.

## How the comparison was made fair

- Same three models as their own notes: TF-IDF + calibrated Linear SVC (T05, retrained), BiLSTM + GloVe (T06),
  DeBERTa-v3-base (T07). Nothing was retrained for T10.
- Same input for every model: each document is cut into the same 60-word pieces (the training format) and
  the piece probabilities are averaged (`doc_proba`). Test and real-world texts are at most 60 words, so
  they are one piece.
- Same sets, scored once:
  - **test**: 2,250 held-out pieces from the training sources;
  - **unseen**: 179 in-scope documents from 9 sources never used in training, full text;
  - **unseen, first 60 words**: the same documents cut short (the format of the T05-T07 notebooks);
  - **real-world**: 18 short in-scope documents written by the team.
  The out-of-scope documents (30 unseen, 6 real-world) are left out: no classifier here can answer
  "out of scope"; that is T08's job.
- Macro F1 is the main metric because errors on a small class matter as much as on a big one. The
  sets are close to balanced, so weighted F1 is almost the same and is kept in `T10_comparison.csv`.
- Every number has a 95% interval (2,000 bootstrap resamples of the documents). The difference between two
  models is tested on the same resamples (paired bootstrap), so "better" means better on the same documents.

The test and "first 60 words" numbers are the ones already in the T05, T06 and T07 notes; the script
reproduces them exactly.

## Results

Macro F1, 95% interval in brackets:

| Set | TF-IDF (T05) | BiLSTM (T06) | **DeBERTa (T07)** |
|---|---|---|---|
| Test (2,250) | 0.958 [0.950-0.966] | 0.963 [0.954-0.970] | **0.984** [0.979-0.989] |
| Unseen, full documents (179) | 0.752 [0.693-0.802] | 0.752 [0.697-0.801] | **0.934** [0.897-0.965] |
| Unseen, first 60 words (179) | 0.763 [0.705-0.814] | 0.752 [0.694-0.803] | **0.883** [0.833-0.924] |
| Real-world (18) | 0.571 [0.337-0.722] | 0.769 [0.500-0.926] | **0.875** [0.611-1.000] |
| Errors: test / unseen full / real-world | 94 / 43 / 7 | 83 / 44 / 4 | **36 / 12 / 2** |

TF-IDF on the whole unseen document as one input (as in `T05_RETRAINED_NOTE.md`) gives 0.751, the same as
with pieces.

DeBERTa minus the other model, macro F1 (paired bootstrap):

| Set | vs TF-IDF | vs BiLSTM |
|---|---|---|
| Test | +0.026 [+0.018, +0.034] | +0.021 [+0.013, +0.030] |
| Unseen, full documents | +0.182 [+0.121, +0.250] | +0.182 [+0.126, +0.243] |
| Real-world | +0.304 [+0.139, +0.437] | +0.106 [-0.110, +0.300] (not significant) |

What the table says:

1. **On known sources the three are close; on new sources they are not.** From test to unseen, TF-IDF and
   BiLSTM lose about 0.21, DeBERTa loses 0.05. The classical models learned each source's words; the
   pretrained model carries more general knowledge of what a complaint or a request looks like.
2. **BiLSTM is not better than TF-IDF** (same conclusion as the T06 note): equal on unseen, +0.005 on test.
   It is ahead on the 18 real-world documents, but 18 documents are too few to rank them.
3. **Reading the whole document matters for DeBERTa only** (0.883 to 0.934). For TF-IDF and BiLSTM it changes
   nothing, because their problem is the vocabulary, not the missing text.
4. **Real-world vs DeBERTa:** the only significant difference is against TF-IDF. With 18 documents one
   error moves the score by about 0.06, so this set is a sanity check, not a ranking.

### Per class (F1)

| Class | Test: TF-IDF / BiLSTM / DeBERTa | Unseen full: TF-IDF / BiLSTM / DeBERTa |
|---|---|---|
| Application | 0.980 / 0.973 / 0.995 | 0.966 / 0.964 / 1.000 |
| Complaint | 0.943 / 0.962 / 0.977 | 0.417 / 0.471 / 0.893 |
| Contract | 0.983 / 0.974 / 0.991 | 1.000 / 0.984 / 1.000 |
| Correspondence | 0.919 / 0.935 / 0.974 | 0.629 / 0.483 / 0.885 |
| Invoice | 0.984 / 0.985 / 0.996 | 0.968 / 1.000 / 1.000 |
| Request | 0.941 / 0.949 / 0.971 | 0.533 / 0.611 / 0.825 |

Application, Contract and Invoice are almost solved by every model: they have a fixed form (a CV, legal
clauses, amounts and totals). The hard classes are Complaint, Request and Correspondence: all three are
free text written by a person to an organisation, and they differ by intent, not by form.

Per unseen source (correct / total):

| Source | Class | TF-IDF | BiLSTM | DeBERTa |
|---|---|---|---|---|
| amazon_reviews | Complaint | 2/15 | 2/15 | 13/15 |
| banking77 | Complaint | 8/15 | 10/15 | 12/15 |
| banking77 | Request | 5/15 | 7/15 | 14/15 |
| business_emails | Correspondence | 7/15 | 1/15 | 12/15 |
| business_emails | Request | 11/15 | 15/15 | 12/15 |
| cover_letters_web | Application | 14/15 | 13/15 | 15/15 |
| invoice_benchmark | Invoice | 30/30 | 30/30 | 30/30 |
| resumes_pdf | Application | 14/14 | 14/14 | 14/14 |
| sec_contracts_2022plus | Contract | 30/30 | 30/30 | 30/30 |
| ubuntu_announce | Correspondence | 15/15 | 13/15 | 15/15 |

DeBERTa confusion matrices (rows = true class):

| Test | App | Compl | Contr | Corr | Inv | Req |
|---|---|---|---|---|---|---|
| Application | 374 | 0 | 0 | 1 | 0 | 0 |
| Complaint | 0 | 366 | 1 | 1 | 0 | 7 |
| Contract | 3 | 1 | 369 | 2 | 0 | 0 |
| Correspondence | 0 | 2 | 0 | 362 | 1 | 10 |
| Invoice | 0 | 1 | 0 | 1 | 373 | 0 |
| Request | 0 | 4 | 0 | 1 | 0 | 370 |

| Unseen, full | App | Compl | Contr | Corr | Inv | Req |
|---|---|---|---|---|---|---|
| Application | 29 | 0 | 0 | 0 | 0 | 0 |
| Complaint | 0 | 25 | 0 | 1 | 0 | 4 |
| Contract | 0 | 0 | 30 | 0 | 0 | 0 |
| Correspondence | 0 | 0 | 0 | 27 | 0 | 3 |
| Invoice | 0 | 0 | 0 | 0 | 30 | 0 |
| Request | 0 | 1 | 0 | 3 | 0 | 26 |

25 of the 36 test errors and all 12 unseen errors are between Complaint, Request and Correspondence.

## Error analysis

Every DeBERTa error on test, unseen (full) and real-world was read by hand: **50 errors** (36 + 12 + 2).
Each got one main cause. The causes and notes are in `reports/T10_error_causes.csv`; `evaluate_models.py`
joins them with the predictions into `reports/T10_error_analysis.csv` and stops if any error has no cause,
so the table cannot go out of date silently.

| Cause | Test | New sources | Total | TF-IDF also wrong | BiLSTM also wrong |
|---|---|---|---|---|---|
| 1. The piece holds no sign of its type | 15 | 0 | 15 | 8 | 4 |
| 2. Complaint and request in the same text | 7 | 5 | 12 | 9 | 9 |
| 3. The gold label is doubtful | 11 | 0 | 11 | 2 | 6 |
| 4. Writing style not seen in training | 0 | 9 | 9 | 4 | 5 |
| 5. Broken or empty text | 3 | 0 | 3 | 3 | 2 |
| **Total** | **36** | **14** | **50** | 26 | 26 |

17 of the 50 are also missed by both other models; these are the genuinely hard documents.

### 1. The piece holds no sign of its type (15, all test)

The test set is made of 60-word pieces, and some pieces of a document do not look like that document type:

| Doc | True -> predicted | The piece |
|---|---|---|
| 1248, 7230 | Contract -> Application | the scope or duties section of a contract; reads like a job advert |
| 9928 | Contract -> Correspondence | a markdown table of SLA uptime figures |
| 8481 | Application -> Correspondence | the publications list of a resume |
| 1850 | Invoice -> Correspondence | the survey footer of a restaurant receipt, no amounts |
| 14817 | Correspondence -> Request | 13-word cut: "This is a good idea but I'd like to discuss w you. Can" |

Six of them are fragments of 16 words or fewer. In the system this matters less: a full document is
read as all its pieces averaged, so one odd piece is outvoted. It is mainly a weakness of how the test set
was built.

### 2. Complaint and request in the same text (12)

The text reports a problem **and** asks for something, so both labels can be defended:

| Doc | True -> predicted | Text |
|---|---|---|
| unseen_034 (banking77) | Complaint -> Request | "I cannot get my virtual card to work." |
| unseen_057 (banking77) | Request -> Complaint | "I thought I was going to get a virtual card but I haven't received it yet, how can we resolve this?" |
| unseen_072 (amazon) | Complaint -> Request | "I love it ... But my glass part has a crack, can you please replace the glass part?" |
| 564 (tickets) | Complaint -> Request | defective product + "I kindly request an exchange for this unit" |
| 6453 (tickets) | Request -> Complaint | subject "Problem: Request for Assistance", body reports a malfunction |

This is a gap in the label definition, not only in the model. T01's guideline should say which wins when a
text has both (for example: "a complaint is any text whose main point is that something went wrong, even
if it also asks for a fix").

### 3. The gold label is doubtful (11, all test)

The model's answer is arguably right and the label is not:

| Doc | Label -> predicted | Why the label is doubtful |
|---|---|---|
| 1772 (Enron) | Correspondence -> Request | asks IT to create a calendar folder; labelled Correspondence because every Enron email is |
| 6930 (Clinton) | Correspondence -> Request | "Request ... Can you track down and email to me?" |
| 14125 (Enron) | Correspondence -> Request | "Can you see if maybe TK can come at 3:00?" |
| 9832 (tickets) | Complaint -> Request | the subject is "Request for IT System Optimization and Troubleshooting" |
| 11621 (tickets) | Complaint -> Request | asks for social media recommendations; nothing is complained about |

Eight are emails labelled by source (all Enron and Clinton emails = Correspondence), three are tickets whose
type field does not match the text (the same ticket labels T09 found unreliable). So about a third of the
test errors are label errors: the true test score is a little higher than 0.984, and the training data
teaches the model some wrong lessons.

### 4. Writing style not seen in training (9, all new sources)

| Doc | True -> predicted | Confidence | What is new |
|---|---|---|---|
| unseen_078, 081, 088 (business emails) | Request -> Correspondence | 0.67, 0.51, 0.67 | long, formal generated emails asking for a meeting or training |
| unseen_096, 100, 102 (business emails) | Correspondence -> Request | 0.51, 0.50, 0.50 | update emails that also "propose an action plan" |
| unseen_069 (amazon) | Complaint -> Correspondence | 1.00 | a long product review; the complaint is told as a story |
| real-world 8 | Invoice -> Request | 1.00 | "Tax Invoice INV-9910 ... Please transfer 45,000 EGP to account ending in 8821." |
| real-world 9 | Invoice -> Request | 1.00 | "Payment Reminder: Invoice #7732 ... Kindly process payment to avoid late fees." |

The six business emails are the useful finding: the model is unsure (0.50-0.67), so a confidence threshold
(T11) can send them to a person. The two real-world invoices are the dangerous kind: wrong at 1.00. The
training invoices are OCR'd receipts and forms; an invoice written as a short message asking for payment
is read as a request. All 30 unseen invoices (real invoice documents) were right, so this is about the
message form, not invoices in general. T01 should add invoices sent as email text.

### 5. Broken or empty text (3, test)

| Doc | True -> predicted | Text |
|---|---|---|
| 8528 (CFPB) | Complaint -> Contract | "Address : , , Phone : ( ) Unified Portfolio Servicing LLC" (content removed by anonymisation) |
| 2821 (CFPB) | Complaint -> Correspondence | words run together by redaction: "ratesthis", "receiveagent" |
| 5027 (synthetic contracts) | Contract -> Complaint | LLM chatter left in a generated contract: "Okay, I understand the context..." |

These should be removed from the data (T01/T03), not fixed in the model.

### Confidence of the errors

| Model | Median confidence, right | Median confidence, wrong | Wrong answers at 0.9 or more |
|---|---|---|---|
| TF-IDF (calibrated) | 0.972 | 0.650 | 14% |
| BiLSTM | 0.999 | 0.831 | 37% |
| DeBERTa | 1.000 | 0.999 | 80% |

(test + unseen full + real-world). DeBERTa is the most accurate and the least honest about its errors:
80% of its errors come at 0.9 or more. A threshold on the raw score would catch the business emails but
not the invoices or the doubtful labels. Calibrating it is the first step of T11.

## Final choice

**DeBERTa-v3-base with full-document reading (`pieces_mean`, `src/smartdoc/long_docs.py`).**

- Best on every set; significantly better than both others on test and unseen, and than TF-IDF on real-world.
- Its unseen errors (12 of 179) are concentrated in the business emails at low confidence, which T11 can route
  to review.
- Cost, CPU only, 4 threads, 40 unseen documents (`reports/T10_latency.csv`):

  | Model | Median per document | 90th percentile | Slowest |
  |---|---|---|---|
  | TF-IDF | 12 ms | 33 ms | 111 ms |
  | BiLSTM | 10 ms | 45 ms | 99 ms |
  | DeBERTa | 58 ms | 487 ms | 625 ms |

  DeBERTa is about 5 times slower at the median and up to 15 times slower on long documents, still under a
  second per document. Times move by a few ms between runs. For T19/T20 this is acceptable for
  document-by-document processing; T20 should measure it again inside the service.
- The TF-IDF model stays registered (`SmartDoc-DocumentType-Baseline`) as a fast fallback, but it should not
  be the main model: on new sources it gets only 10 of 30 Complaints and 16 of 30 Requests right
  (unseen F1 0.42 and 0.53).

## Limits

- Real-world is 18 documents and unseen 179: intervals are wide (see above). Unseen has no IT tickets and
  only 9 sources.
- The error causes were assigned by one reader; several errors could fit two causes, each got its main one.
- The test errors include label errors (cause 3), so test scores are slightly pessimistic, and every model is
  scored against the same doubtful labels.

## For the team

- **T01:** decide the Complaint vs Request rule for texts that do both; stop labelling Enron/Clinton emails
  by source; add invoices written as short messages; drop the broken CFPB and synthetic texts listed above.
- **T11:** start from DeBERTa; its raw scores are not calibrated (median 0.999 on errors).
- **T17:** the 50 errors in `reports/T10_error_analysis.csv` are ready-made cases for the explanation examples.
