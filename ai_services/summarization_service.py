from pathlib import Path
BASE = Path(__file__).resolve().parent   # this folder (was: smartdoc_data_for_ai_services/)
import re
import numpy as np
from word_vectors import Word2Vec   # gensim-free reader, see word_vectors.py
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
#load the saved model
w2v_model = Word2Vec.load(BASE / "models/word2vec.model")
#sent preprocessing
def split_sent(text):
    text = re.sub(r"[•●▪■]", "\n", text)
    sents = re.split(r"(?<=[.!?])\s+|\n+", text)
    sents = [
        re.sub(r"\s+", " ", sent).strip()
        for sent in sents if sent.strip()
    ]
    return sents
#word tokenization
def tokenize(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", "", text)
    tokens = re.findall(r"[a-z0-9]+", text)
    return tokens
#sentence embedding
def sent_embedding(sent):
    tokens = tokenize(sent)
    vectors = [ w2v_model.wv[word] for word in tokens if word in w2v_model.wv ]
    if not vectors:
        return np.zeros(w2v_model.vector_size)
    return np.mean(vectors, axis=0)
#tf-idf summarization
def tfidf_summ(text, num_sents=3):
    sents = split_sent(text)
    if len(sents) <= num_sents:
        return " ".join(sents)
    tfidf = TfidfVectorizer(stop_words="english")
    try:
        tfidf_matrix = tfidf.fit_transform(sents)
    except ValueError:
        return " ".join(sents[:num_sents])
    sent_score = np.asarray( tfidf_matrix.mean(axis=1) ).flatten()
    top_indices = np.argsort(sent_score)[-num_sents:]
    top_indices = sorted(top_indices)
    summ = " ".join(sents[i] for i in top_indices)
    return summ
#summarization function
def summarize_document(text, num_sents=3):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Text is empty or invalid")
    if not isinstance(num_sents, int) or num_sents < 1:
        raise ValueError("Invalid number of sentences")
    sents = split_sent(text)
    if len(sents) <= num_sents:
        return " ".join(sents)
    embed = np.array([ sent_embedding(sent) for sent in sents ])
    valid_indices = np.where( np.linalg.norm(embed, axis=1) > 0 )[0]
    #fallback to tf-idf
    if len(valid_indices) < num_sents:
        return tfidf_summ(text, num_sents)
    valid_embed = embed[valid_indices]
    centroid = np.mean( valid_embed, axis=0, keepdims=True )
    sent_score = cosine_similarity( valid_embed, centroid ).flatten()
    top_indices = np.argsort(sent_score)[-num_sents:]
    top_indices = valid_indices[top_indices]
    top_indices = sorted(top_indices)
    summ = " ".join(sents[i] for i in top_indices)
    return summ
#testing the function
if __name__ == "__main__":
    import pandas as pd
    import time
    df = pd.read_csv( BASE / "unseen_test_full_docs.csv" )
    text = df["text"].iloc[0]
    start_time = time.perf_counter()
    summary = summarize_document(text, num_sents=3)
    end_time = time.perf_counter()
    print("Summary:")
    print(summary)
    print("Original Word Count:")
    print(len(text.split()))
    print("Summary Word Count:")
    print(len(summary.split()))
    print("Compression Rate:")
    print((1 - len(summary.split()) / len(text.split())) * 100)
