from pathlib import Path
BASE = Path(__file__).resolve().parent   # this folder (was: smartdoc_data_for_ai_services/)
import pandas as pd
import numpy as np
import re
import joblib
from sklearn.metrics.pairwise import cosine_similarity
#load model and threshold
tfidf = joblib.load(BASE / "models/duplicate_tfidf_v2.pkl")
threshold = joblib.load(BASE / "models/duplicate_threshold_v2.pkl")
#load data
df = pd.read_csv(BASE / "unseen_test_full_docs.csv")
df = df.dropna(subset=["text"]).reset_index(drop=True)
#text preprocessing
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+","",text)
    text = re.sub(r"\s+"," ",text).strip()
    return text
df["clean_text"] = df["text"].apply(clean_text)
tfidf_matrix = tfidf.transform(df["clean_text"])
#check important differences
def check_difference(text1,text2):
    numbers1 = sorted(re.findall(r"\b\d+(?:[.,]\d+)*\b",text1))
    numbers2 = sorted(re.findall(r"\b\d+(?:[.,]\d+)*\b",text2))
    neg1 = bool(re.search(r"\b(not|never|no|cannot)\b|n't\b",text1))
    neg2 = bool(re.search(r"\b(not|never|no|cannot)\b|n't\b",text2))
    return numbers1 != numbers2 or neg1 != neg2
#duplicate detection
def find_duplicates(text,doc_id=None):
    text = clean_text(text)
    if not text:
        return []
    query_vector = tfidf.transform([text])
    scores = cosine_similarity(query_vector,tfidf_matrix).flatten()
    scores = np.clip(scores,0,1)
    results = df[["doc_id","text","label","clean_text"]].copy()
    results["score"] = scores
    results.loc[results["clean_text"] == text,"score"] = 1.0
    results = results[results["score"] >= threshold].copy()
    if results.empty:   # added for the app: no candidate above the threshold (apply() on an empty frame breaks the next line)
        return []
    results = results[~results["clean_text"].apply( lambda doc:check_difference(text,doc) )].copy()
    if doc_id is not None:
        results = results[results["doc_id"] != doc_id].copy()
    results = results.sort_values("score",ascending=False)
    results["snippet"] = results["text"].str[:200]
    return results[["doc_id","label","score","snippet"]].to_dict(orient="records")
#testing
if __name__ == "__main__":
    text = df["text"].iloc[0]
    print("threshold:",threshold)
    print(pd.DataFrame(find_duplicates(text)))
