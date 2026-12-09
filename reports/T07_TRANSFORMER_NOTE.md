# T07 - Transformer

Notebooks: `notebooks/T07_transformer_base.ipynb` (base) and `notebooks/T07_transformer_large.ipynb` (large),
trained on a GPU VM (A100 80GB) with the inputs in `data/kaggle/`. Models: `models/deberta-v3-base` (used by the
system) and `models/deberta-v3-large` (kept for the comparison). The notebooks' predictions are in
`reports/T07_deberta-v3-{base,large}_{test,unseen}_predictions.csv`.
Full-document inference: `src/smartdoc/long_docs.py`, evaluated with `scripts/eval_long_docs.py`.
All runs are in the shared MLflow (`mlflow.db`, experiment `T07-transformer`); the VM runs were copied
there from the VM's own MLflow file, which is no longer kept.

## Final model

**DeBERTa-v3-base**, fine-tuned 6 epochs, max 128 tokens, batch 16, AdamW lr 2e-5, warmup 10%,
weight decay 0.01, bfloat16, best epoch chosen on validation macro F1.
A full document is cut into 60-word pieces (the same cut as the training data), every piece is
classified, and the piece probabilities are averaged (`pieces_mean`).

| Set | Macro F1 |
|---|---|
| Validation | 0.985 |
| Test (same sources as training) | 0.984 |
| Unseen sources, first 60 words only (as in the notebook) | 0.883 |
| Unseen sources, full documents (`pieces_mean`) | **0.934** |

## Candidates considered

All candidates are English-only by choice: the system targets English documents.

| Model | Params | Time per epoch | Val F1 | Test F1 | Unseen F1 (first 60 words) |
|---|---|---|---|---|---|
| TF-IDF + calibrated Linear SVC (T05, retrained) | - | seconds (CPU) | 0.961 | 0.958 | 0.763 |
| BiLSTM + GloVe (T06) | 1.4M | - | 0.964 | 0.963 | 0.752 |
| DeBERTa-v3-base | 184M | 53 s (A100) | 0.985 | 0.984 | 0.883 |
| DeBERTa-v3-large | 435M | 184 s (A100) | 0.990 | 0.985 | 0.887 |

DeBERTa-v3 needs bfloat16 or float32: in float16 the loss overflows to NaN and the model does not learn.
The large model also needed gradient checkpointing and a lower learning rate (1e-5).

### Why base and not large

- **Same number of errors.** On the unseen sources both got 158 of 179 right (accuracy 0.883). The large
  model's higher macro F1 comes from moving errors between classes, not from fewer errors.
- **Large was better on Request (0.82 vs 0.69), but worse on Complaint (0.85 vs 0.88) and Application
  (0.89 vs 0.95).** The Request gain is 5 documents, almost all from one source (`business_emails`),
  in a class of 30. One seed per model, so this is within run-to-run noise (T06 saw 0.03 between two
  runs with identical settings). On the test set, with 375 Requests, the two are equal (0.970 vs 0.972).
- **The unseen set is for measuring, not choosing.** On validation the gap is 0.005.
- **Cost.** Large is 2.4x the size and about 3.5x slower, and the demo runs on a laptop CPU (T20).

## Long documents

The model is trained on pieces of at most 60 words (`window` in `configs/data.yaml`), which is
80-100 tokens, so 128 tokens already covers a whole training sample. Real uploads are longer: in the
unseen set 138 of 179 documents have more than 60 words (median 185, longest about 42,000).

The notebook measured only the first 60 words of each unseen document. `scripts/eval_long_docs.py`
compares strategies on the full texts (179 documents, the 10 OutOfScope ones left out). Times are on a
laptop GPU (RTX 3050), per document.

| Strategy | What the model sees | Macro F1 | Errors | Request F1 | Correspondence F1 | ms/doc |
|---|---|---|---|---|---|---|
| `first_60_words` | first piece only | 0.883 | 21 | 0.692 | 0.784 | 21 |
| `truncate_128_tokens` | first 128 tokens | 0.938 | 11 | 0.828 | 0.909 | 23 |
| `truncate_512_tokens` | first 512 tokens | 0.923 | 14 | 0.825 | 0.885 | 41 |
| `head_tail_512_tokens` | first 128 + last 382 tokens | 0.917 | 15 | 0.825 | 0.885 | 41 |
| **`pieces_mean`** | every 60-word piece (max 64), probabilities averaged | **0.934** | 12 | 0.825 | 0.885 | 100 |
| `pieces_vote` | every piece, majority vote | 0.938 | 11 | 0.828 | 0.909 | 98 |
| `pieces_max` | every piece, most confident one decides | 0.934 | 12 | 0.836 | 0.877 | 98 |

### What helped

- **Reading past the first 60 words** removed about half of the errors (21 to 11-12). The gain is in the
  classes that failed before: Request 0.69 to 0.83, Correspondence 0.78 to 0.91, Application 0.95 to 1.00.
  A business email often states its request after a greeting and some context, and a cover letter only
  looks like an application after the first paragraph. With the full text, base on Request (0.83) is
  already better than large on the first 60 words (0.82).

### What did not help

- **Feeding 512 tokens at once** (`truncate_512`, `head_tail`) was worse than 128 tokens and broke a few
  Contract and Invoice documents that every other strategy gets right. The model never saw inputs that
  long in training.

### Choice: `pieces_mean`

`truncate_128`, `pieces_vote`, `pieces_mean` and `pieces_max` are 11-12 errors apart, which is one
document and not a real difference. `pieces_mean` is chosen for reasons other than the score:
- it reads the whole document, not only the start, which matters for long contracts and reports;
- it feeds the model inputs shaped like its training data;
- it gives smooth probabilities, which T08 (out-of-scope) and T11 (thresholds) need. A vote only gives
  shares like 2/3.

It is 4-5x slower than truncation on GPU; T20 should measure it on CPU. The cap of 64 pieces keeps very
long files bounded. `truncate_128_tokens` is the fallback if it is too slow.

## Where it still fails (`pieces_mean`, 12 errors)

| Source | Errors | What happens |
|---|---|---|
| banking77 | 4 of 30 | Short messages (8-21 words) where Complaint and Request overlap: "I need help getting the virtual card to work." is labelled Complaint, predicted Request. Confidence 0.99+. |
| business_emails | 6 of 30 | Request and Correspondence swapped both ways. Confidence 0.50-0.67. |
| amazon_reviews | 2 of 15 | Product reviews read as Correspondence or Request. |

- The `business_emails` errors are now **unsure** (about 0.5-0.67). T11 can send them to a person.
- The short `banking77` messages are wrong **with 0.99+ confidence**, so a threshold will not catch them.
  Several are borderline: "I need help getting the virtual card to work." could fairly be either class.
  T10 should decide whether these are model errors or unclear labels.
- The scores are not calibrated: before this change the median confidence of a wrong answer was 0.997.
  T11 should calibrate before choosing thresholds.

## Caveats

- One seed per model; differences of 1-2 documents on the unseen set are noise.
- The unseen set has 179 documents (about 30 per class): one document is about 0.6 points of accuracy.
- The long-document strategies were compared on the unseen set, as there is no other set of full
  documents. The choice above rests on design reasons, not on the score gap.
