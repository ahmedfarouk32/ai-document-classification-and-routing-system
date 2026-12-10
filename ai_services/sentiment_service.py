from pathlib import Path
BASE = Path(__file__).resolve().parent   # this folder (was: smartdoc_data_for_ai_services/)
import joblib
import re
#load the saved model
model = joblib.load(BASE / "models/sentiment_model.pkl")
tfidf = joblib.load(BASE / "models/sentiment_tfidf.pkl")
#text preprocessing
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()
#sentiment prediction function
def predict_sentiment(text):
    text = clean_text(text)
    if not text:
        raise ValueError("Text is empty")
    text_tfidf = tfidf.transform([text])
    prediction = model.predict(text_tfidf)
    return str(prediction[0])
#testing the function
if __name__ == "__main__":
    print(predict_sentiment("I am very disappointed with your service."))
    print(predict_sentiment("Thank you for your excellent support."))
    print(predict_sentiment("Please send me the requested document."))
