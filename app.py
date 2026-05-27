import os
import re
import string
import pickle

from flask import Flask, render_template, request, jsonify
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

import nltk
nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)

app = Flask(__name__)

MODEL_PATH = os.path.join("output", "model.pkl")
VECTORIZER_PATH = os.path.join("output", "vectorizer.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

with open(VECTORIZER_PATH, "rb") as f:
    vectorizer = pickle.load(f)

stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()


def preprocess(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = text.strip()
    words = text.split()
    words = [w for w in words if w not in stop_words]
    words = [stemmer.stem(w) for w in words]
    return " ".join(words)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    message = data.get("message", "")

    if not message.strip():
        return jsonify({"error": "empty message"}), 400

    cleaned = preprocess(message)
    features = vectorizer.transform([cleaned])
    prediction = model.predict(features)[0]
    label = "spam" if prediction == 1 else "ham"

    decision = model.decision_function(features)[0]
    confidence = min(abs(float(decision)) / 2.0, 1.0)
    confidence = round(confidence * 100, 1)

    return jsonify({
        "label": label,
        "confidence": confidence,
        "cleaned": cleaned
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
