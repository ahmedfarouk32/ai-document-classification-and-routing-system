from pathlib import Path
BASE = Path(__file__).resolve().parent   # this folder (was: smartdoc_data_for_ai_services/)
import pandas as pd
import numpy as np
import re
import joblib
from word_vectors import Word2Vec   # gensim-free reader, see word_vectors.py
from sklearn.metrics.pairwise import cosine_similarity
#load model and data
w2v_model = Word2Vec.load(BASE / "models/word2vec.model")
idf_weights = joblib.load(BASE / "models/search_idf_weights.pkl")
embed_matrix = np.load(BASE / "models/search_embeddings.npy")
df = pd.read_csv(BASE / "models/search_documents.csv")
#text preprocessing
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
#word tokenization
def tokenize(text):
    text = clean_text(text)
    return re.findall(r"[a-z0-9]+",text)
#document embedding
def doc_embed(text):
    tokens = tokenize(text)
    vectors = []
    weights = []
    for word in tokens:
        if word in w2v_model.wv and word in idf_weights:
            vectors.append(w2v_model.wv[word])
            weights.append(idf_weights[word])
    if not vectors:
        return np.zeros(w2v_model.vector_size)
    return np.average(vectors,axis=0,weights=weights)
#apply bm25
from sklearn.feature_extraction.text import CountVectorizer
bm25 = CountVectorizer(stop_words="english")
bm25_matrix = bm25.fit_transform(df["text"].apply(clean_text))
doc_lengths = np.asarray(bm25_matrix.sum(axis=1)).flatten()
avg_length = doc_lengths.mean()
n = len(df)
doc_freq = np.asarray((bm25_matrix > 0).sum(axis=0)).flatten()
idf = np.log(1+(n-doc_freq+0.5)/(doc_freq+0.5))
def bm25_score(query):
    tokens = set(bm25.build_analyzer()(clean_text(query)))
    scores = np.zeros(n)
    k1 = 1.5
    b = 0.75
    for word in tokens:
        if word not in bm25.vocabulary_:
            continue
        idx = bm25.vocabulary_[word]
        tf = bm25_matrix[:,idx].toarray().flatten()
        scores += idf[idx]*(tf*(k1+1))/(tf+k1*(1-b+b*doc_lengths/avg_length))
    return scores
#hybrid semantic search
def semantic_search(query,top_k=5):
    if not query.strip() or top_k <= 0:
        return []
    query_vector = doc_embed(query).reshape(1,-1)
    w2v_scores = cosine_similarity(query_vector,embed_matrix).flatten()
    w2v_scores = np.clip(w2v_scores,0,1)
    bm25_scores = bm25_score(query)
    if bm25_scores.max() > 0:
        bm25_scores = bm25_scores/bm25_scores.max()
    scores = 0.7*bm25_scores+0.3*w2v_scores
    top_indices = np.argsort(scores)[-top_k:][::-1]
    results = df.iloc[top_indices][["doc_id","text","label"]].copy()
    results["score"] = scores[top_indices]
    results = results[results["score"] > 0].copy()
    results["snippet"] = results["text"].str[:200]
    return results[["doc_id","label","score","snippet"]].to_dict(orient="records")
#testing
if __name__ == "__main__":
    query = "customer complaint about delayed delivery"
    print(pd.DataFrame(semantic_search(query)).to_string(index=False))
