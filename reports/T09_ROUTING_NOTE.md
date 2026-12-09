# T09 - Department routing

Code: `src/smartdoc/routing.py` (`Router`, `ZeroShotDepartments`), `src/smartdoc/departments.py` (keyword and
HR rules), `configs/routing.yaml` (routing table, labelling guideline, zero-shot descriptions),
`scripts/relabel_departments.py` (one department definition for all sources), `scripts/train_routing.py`
(training and comparison). Models: `models/routing/` (`design.json` says which design is in use).
Results: `reports/T09_*.csv` (results before the labels were unified: `reports/T09_before_unify/`),
MLflow experiment `T09-routing`.

## Final design

1. The T07 transformer predicts the document type.
2. Application, Contract, Correspondence and Invoice go to their fixed department (routing table from T01):
   Human Resources, Legal, General Administration, Finance.
3. Complaints and Requests:
   - Human Resources if an HR keyword is present (leave, payroll, hiring, ...);
   - otherwise the keyword rules decide when they are clear (one department leads by 2 keywords or more);
   - otherwise the **average of two department models**: a TF-IDF + calibrated linear SVC trained on our data,
     and a zero-shot NLI model (`MoritzLaurer/deberta-v3-base-zeroshot-v2.0`) that was never trained on our
     data and only reads a one-line description of each department.

`Router.route(text)` returns the type, the department, both confidences and which rule decided.

| Set | Accuracy | Macro F1 | Complaints and Requests only |
|---|---|---|---|
| Validation | 0.965 | 0.960 | 0.912 |
| Test (same sources as training) | 0.964 | 0.959 | 0.907 |
| Unseen sources (179 documents) | 0.883 | 0.923 | **0.683** (41/60) |
| Real-world, team-written (18 documents) | 0.944 | 0.889 | 5/6 |

Per department, test set: Customer Service F1 0.89, Finance 0.97, General Administration 0.97,
Human Resources 0.99, IT & Technical Support 0.95, Legal 0.99 (`reports/T09_chosen_design_per_department.csv`).

The other four types are routed by the table, so their department is right whenever their type is.
For Complaints and Requests from new sources, about 2 in 3 reach the right department.

## How the routing labels are defined (research)

Only Complaints and Requests need routing by content. Their department labels came from each source's own
metadata (`src/smartdoc/sources.py`):

| Source | Label came from | Learnable from the text? |
|---|---|---|
| Bitext | the intent (payment, invoice, refund -> Finance; others -> Customer Service) | yes (95% vs 68% majority, 5-fold) |
| CFPB complaints | the financial product (loans, debt -> Finance; cards, banking -> Customer Service) | yes (81% vs 61%) |
| Enron emails | all General Administration | one department per source |
| Support tickets | the ticket queue | **no** (68% vs 63% majority) |

**The support-ticket queue labels are close to random.** The same text ("digital strategies for brand
growth") appears under four departments, a data breach is under Customer Service, and all 32 "Human
Resources" tickets are technical support requests. Tickets are a third of the Complaints and Requests and
the only source of IT & Technical Support.

### One definition for every source

All Complaint and Request departments were relabelled with the guideline in `configs/routing.yaml`
(`data/labels/departments_unified.csv`; the original data files are unchanged):

- **Tickets** (1,711 documents, 34% changed): keyword rules (`suggest_department`) on the full ticket text
  decided 1,554; the 157 they could not decide were read and labelled by hand. A check of 80 random rule
  labels found about 95% correct, after which money words such as "billing" and "refund" were made to count
  twice. One ticket is in German although the source was filtered to English.
- **Bitext** (1,436, 19% changed): by intent. A cancellation fee is Finance; sign-up problems and password
  recovery are IT (login and access).
- **CFPB** (920, 9% changed): debt, loans, mortgages and money transfers are Finance; for cards and bank
  accounts, a complaint about money taken (at least two of charges, fees, refunds, billing, transactions) is
  Finance, otherwise Customer Service. Labels are set per complaint, so a short piece of a complaint keeps
  the complaint's department even if the piece itself has no money words.

### Human Resources

There are no real HR complaints or requests in the data (the 32 labelled HR were technical tickets), so HR
is decided by a keyword rule and not learned. It works on the one HR request in the real-world set; it is
otherwise untested.

## Options considered

Macro F1 over departments, all document types; last two columns: Complaints and Requests only.

| Design | How Complaints and Requests are routed | Val | Test | Unseen | Unseen C/R | Real-world C/R |
|---|---|---|---|---|---|---|
| Rules only | keyword rules | 0.882 | 0.889 | 0.923 | 0.733 | 6/6 |
| One model | one model predicts the department of any document (transformer features) | 0.860 | 0.869 | 0.842 | 0.500 | 0/6 |
| Two steps, transformer features | department model on the T07 features | 0.882 | 0.898 | 0.808 | 0.383 | 2/6 |
| Two steps, TF-IDF | TF-IDF department model | 0.957 | 0.960 | 0.876 | 0.533 | 3/6 |
| Hybrid, TF-IDF | clear keyword rules, then TF-IDF | 0.957 | 0.962 | 0.891 | 0.583 | 5/6 |
| Two steps, zero-shot | zero-shot model | 0.862 | 0.889 | 0.932 | 0.700 | 5/6 |
| Hybrid, zero-shot | clear keyword rules, then zero-shot | 0.865 | 0.892 | 0.932 | 0.700 | 5/6 |
| **Hybrid, ensemble** | clear keyword rules, then average of TF-IDF and zero-shot | **0.960** | 0.959 | 0.923 | 0.683 | 5/6 |

- **Two steps beat one model.** Four types need no model; a single model has to relearn the table.
- **TF-IDF beats the transformer features for departments** (0.82 vs 0.64 macro F1 on test, Complaints and
  Requests only). The transformer was fine-tuned to tell document types apart, so its features keep little
  about the topic (billing vs software), which is what decides the department.
- **The trained model is strong on known sources, the zero-shot model on new ones.** On Complaints and
  Requests: 0.91 vs 0.74 on test, 0.58 vs 0.70 on unseen sources.
- **The ensemble keeps most of both** (0.907 on test, 0.683 on unseen) and has the best validation score,
  so it was chosen by the rule set beforehand: best validation macro F1 (designs within 0.005 count as a tie,
  broken by the score on new sources; that tie rule was added after the first results, and here the ensemble
  is best on validation outright). The equal weights were fixed before seeing its results, not tuned.
- Rules only scores well on the unseen set, but that set was labelled with the same guideline the rules were
  written from (see caveats), and rules are weak on known sources (0.71 on test Complaints and Requests).

## Does the model learn the source? Leave-one-source-out

Each source was left out of training and used as the test set (Complaints and Requests, accuracy).

| Held-out source | TF-IDF | Transformer features | Zero-shot (never trained) | **Ensemble** |
|---|---|---|---|---|
| Bitext | 0.27 | 0.15 | 0.68 | **0.54** |
| CFPB | 0.20 | 0.23 | 0.43 | **0.30** |
| Tickets | 0.12 | 0.09 | 0.86 | **0.63** |

Accuracies below 50% on two-department sources mean the model also sends many documents to departments
that source does not have (IT, General Administration).

- **Trained models do not carry over to a source they have not seen.** They learn how each source writes, not
  only what it is about: Customer Service is learned from Bitext and CFPB phrasing, IT from synthetic
  tickets, General Administration from Enron emails.
- **One label definition did not fix this.** Before unifying, TF-IDF scored 0.24 / 0.21 / 0.11 on the same
  held-out sources; after, 0.27 / 0.20 / 0.12. The definitions were worth fixing (they were contradictory),
  but the source effect comes from writing style. On unseen Complaints and Requests, hybrid TF-IDF went from
  0.633 to 0.583 after unifying (3 documents, within noise).
- **The zero-shot model is what reduced it**: it has never seen any of our sources. In the ensemble it lifts
  a held-out source from 0.12-0.27 to 0.30-0.63.

## Where it still fails on new sources (Complaints and Requests, 19 of 60 wrong)

| Source | Wrong | What happens |
|---|---|---|
| business_emails | 8/15 | General Administration requests (meetings, partnerships, service inquiries) routed to IT: 6 by the department models, 1 by the keyword rules (a cybersecurity inquiry, listed with IT as its alternative); 1 to Customer Service. Before the zero-shot model: 10/15. |
| banking77 | 7/30 | Short card and PIN questions sent to IT (4); the other 3 mixed up between Customer Service, Finance and General Administration. |
| amazon_reviews | 4/15 | Product complaints sent to General Administration or Finance (1 through a wrong document type). |

3 of the 19 went to the department listed as the alternative reading in `unseen_departments.csv`.

## What would help next

- **Real department labels from the business**: one agreed definition, applied to one labelled set.
- **General Administration examples that are not Enron**, and IT examples that are not synthetic tickets.
- **T11**: done. Departments chosen by the model below 0.573 confidence go to review (`configs/confidence.yaml`,
  `reports/T11_CONFIDENCE_NOTE.md`).

## Caveats

- **The unseen labels were proposed automatically** (one pass) with the guideline in `configs/routing.yaml`
  (`data/external/unseen_departments.csv`, 9 of 60 marked as having a second reading). The same guideline was
  used to write the keyword rules, relabel the training data and write the zero-shot descriptions, which
  favours those on this set. **No person has reviewed them**: the team decided (2026-12-09) not to, for lack of
  time. So the unseen department numbers are measured against one reader's labels and may be optimistic.
  The review files are kept in case someone does it later (`reviewed` column, and the 50 tickets in
  `data/labels/ticket_departments_review.csv`); after a review, rerun `python scripts/train_routing.py`.
- Most training and test labels for tickets come from the keyword rules, so test and validation scores partly
  measure how well the models copy those rules.
- The unseen set has no IT & Technical Support documents, and the real-world set has one: IT routing on new
  sources is untested.
- The zero-shot model adds a second transformer (184M parameters) to every Complaint and Request; T20 should
  measure its CPU time.
- Real-world: 6 Complaints and Requests. Unseen: 60. One document is 17 and 1.7 points respectively.
