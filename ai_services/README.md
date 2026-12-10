# SmartDoc AI services

Built by the AI services team; connected to the demo app by `app/services.py`.

| Service | File | Function | Method |
|---|---|---|---|
| Summary | `summarization_service.py` | `summarize_document(text, num_sents=3)` | word2vec sentence centroid, TF-IDF fallback |
| Sentiment | `sentiment_service.py` | `predict_sentiment(text)` | TF-IDF + balanced linear SVM (negative / neutral / positive) |
| Duplicates | `duplicate_service.py` | `find_duplicates(text, doc_id=None)` | character TF-IDF + rules (numbers and negations must match) |
| Search | `search_service.py` | `semantic_search(query, top_k=5)` | BM25 + IDF-weighted word2vec |

In the app, summary, sentiment and duplicates run on every new document and show on its result card;
search has its own page. Duplicates are looked up in `unseen_test_full_docs.csv` and search covers the
15,000 documents in `models/search_documents.csv` (static files, not the app's database).

Evaluation (`evaluation/final_results.csv`): sentiment accuracy 0.61 (macro F1 0.59, 100 test texts);
duplicates accuracy 0.89 on synthetic pairs; search precision@5 0.33 (20 queries); summary rated
4.6 / 5 for accuracy and 3.0 / 5 for usefulness (30 documents). The sentiment and relevance labels and
the summary ratings still need a human review.

## Changes from the team's folder

- File paths are relative to this folder (`BASE`) instead of `smartdoc_data_for_ai_services/`, so the
  services load wherever the app is started.
- `word2vec.model` is replaced by `models/word2vec_vectors.npz`, the same vectors exported once with
  gensim 4.4, read by `word_vectors.py`. gensim does not install on Python 3.14; the vectors are identical.
- `duplicate_service.py`: returns an empty list when no document passes the threshold (it raised
  `KeyError: 'score'` in that case).

Each file still runs on its own for a quick check, e.g. `python ai_services/sentiment_service.py`.
