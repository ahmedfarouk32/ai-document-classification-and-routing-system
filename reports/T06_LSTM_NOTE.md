# T06 - LSTM

Notebook: `notebooks/T06_lstm.ipynb`. Runs are logged to MLflow (experiment `T06-lstm`).
Model saved to `models/lstm.pt`.

## Final model

BiLSTM, hidden size 128, GloVe 100d embeddings (fine-tuned), input `text` (stopwords kept),
max 60 tokens, Adam lr 1e-3, dropout 0.3, early stopping on validation macro F1 (patience 3).

| Set | Macro F1 |
|---|---|
| Validation | 0.964 |
| Test (same sources as training) | 0.963 |
| Unseen sources (179 docs, first 60 words, run once) | 0.752 |

Compared with the T05 baseline (TF-IDF + calibrated Linear SVC, retrained on the same data,
see `reports/T05_RETRAINED_NOTE.md`), on the same inputs:

| Set | BiLSTM | TF-IDF baseline |
|---|---|---|
| Test | 0.963 | 0.958 |
| Unseen sources, first 60 words | 0.752 | 0.763 |

The LSTM is not clearly better than the baseline: +0.005 on test, -0.011 on unseen, both within
noise (on 179 documents one document is about 0.6 points). An earlier version of this note gave
0.70 for TF-IDF on unseen; that number had no logged run behind it and is replaced by the one above.

Per class on unseen sources:

| Class | F1 |
|---|---|
| Invoice | 0.983 |
| Contract | 0.968 |
| Application | 0.906 |
| Request | 0.623 |
| Correspondence | 0.576 |
| Complaint | 0.456 |

The experiments below were run with the first version of the notebook (`notebooks/old/T06_lstm_v1.ipynb`).
The final notebook is a simpler rewrite with the same settings as run 6. The first version's run 6 scored
0.782 on the unseen sources, this one 0.752. Same setup, different random start: on 179 documents one
document is about 0.6 points, so a gap of 0.03 is within run-to-run noise. The unseen set was not used
to choose between them.

## Experiments

One change at a time from the defaults (BiLSTM, hidden 128, embeddings from scratch, `text_classical`).

| Run | Change | Val F1 | Test F1 |
|---|---|---|---|
| 1 | defaults | 0.944 | 0.935 |
| 2 | unidirectional | 0.936 | 0.929 |
| 3 | GloVe | 0.957 | 0.957 |
| 4 | keep stopwords (`text`) | 0.943 | 0.945 |
| 5 | GloVe + hidden 256 | 0.962 | 0.946 |
| 6 | GloVe + keep stopwords | **0.965** | **0.960** |

## What helped

- **GloVe** gave the biggest gain (+0.013 val). Training starts from word vectors that already
  know "invoice" is close to "bill", which matters with only 10.5k training samples. It also
  converged faster: val F1 0.91 after one epoch, against 0.77 from scratch.
- **Bidirectional** helped a little (+0.008 val over one direction). The model sees both the
  start and the end of the text when it decides.
- **Keeping stopwords** did nothing on its own, but helped together with GloVe. Without GloVe the
  model has to learn what "could", "please" or "not" mean from scratch; with GloVe those words
  already carry meaning, and they are exactly the words that separate a request from a complaint.

## What did not help

- **Hidden size 256**: about the same validation F1 as 128, lower test F1, twice the parameters.

## Where it still fails

On unseen sources the model is close to perfect on Contract, Invoice and Application, and weak on
Complaint, Request and Correspondence. Those three differ by the purpose of a message rather than its
vocabulary, which matches what the leave-one-source-out check showed before training. This is the
gap to watch in T07. (T07 closed most of it: see `reports/T07_TRANSFORMER_NOTE.md`.)
