import os
import re
import joblib
import gradio as gr

# load the saved model
lr, tfidf, stop_words = joblib.load("model.pkl")


# same cleaning as in the notebook
def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|pic\.twitter\S+|@\w+|www\.\S+", " ", text)
    text = re.sub(r"\S+ \(reuters\)|reuters|featured image|getty images|21st century wire|\bvia\b|\bvideo\b", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    words = [w for w in text.split() if w not in stop_words]
    return " ".join(words)


def predict(news):
    clean = clean_text(news)
    if clean == "":
        return "Please paste some news first"
    label = lr.predict(tfidf.transform([clean]))[0]
    return "True" if label == 1 else "Fake"


gr.Interface(fn=predict, inputs="text", outputs="text", title="Fake News Detector").launch(
    server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 10000)))
