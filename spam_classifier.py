import pandas as pd
import numpy as np
import re
import string
import pickle
import os
import warnings

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

warnings.filterwarnings("ignore")

nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)


def load_dataset(filepath):
    df = pd.read_csv(filepath, encoding="latin-1")
    df = df.iloc[:, :2]
    df.columns = ["label", "message"]
    df["label_encoded"] = df["label"].map({"ham": 0, "spam": 1})
    return df


def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = text.strip()
    return text


def remove_stopwords(text):
    stop_words = set(stopwords.words("english"))
    words = text.split()
    filtered = [w for w in words if w not in stop_words]
    return " ".join(filtered)


def apply_stemming(text):
    stemmer = PorterStemmer()
    words = text.split()
    stemmed = [stemmer.stem(w) for w in words]
    return " ".join(stemmed)


def preprocess_messages(df):
    df["cleaned"] = df["message"].apply(clean_text)
    df["cleaned"] = df["cleaned"].apply(remove_stopwords)
    df["cleaned"] = df["cleaned"].apply(apply_stemming)
    return df


def add_feature_columns(df):
    df["msg_length"] = df["message"].apply(len)
    df["word_count"] = df["message"].apply(lambda x: len(x.split()))
    return df


def explore_dataset(df, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    print("Dataset shape:", df.shape)
    print("\nLabel distribution:")
    print(df["label"].value_counts())
    print("\nSample messages:")
    print(df.head(10).to_string(index=False))
    print()

    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["label"].value_counts()
    ax.bar(counts.index, counts.values, color=["#2ecc71", "#e74c3c"])
    ax.set_title("Spam vs Ham Distribution")
    ax.set_xlabel("Label")
    ax.set_ylabel("Count")
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "label_distribution.png"), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ham_lengths = df[df["label"] == "ham"]["msg_length"]
    spam_lengths = df[df["label"] == "spam"]["msg_length"]

    axes[0].hist(ham_lengths, bins=50, alpha=0.7, color="#2ecc71", label="Ham")
    axes[0].hist(spam_lengths, bins=50, alpha=0.7, color="#e74c3c", label="Spam")
    axes[0].set_title("Message Length Distribution")
    axes[0].set_xlabel("Character Count")
    axes[0].set_ylabel("Frequency")
    axes[0].legend()

    ham_words = df[df["label"] == "ham"]["word_count"]
    spam_words = df[df["label"] == "spam"]["word_count"]

    axes[1].hist(ham_words, bins=40, alpha=0.7, color="#2ecc71", label="Ham")
    axes[1].hist(spam_words, bins=40, alpha=0.7, color="#e74c3c", label="Spam")
    axes[1].set_title("Word Count Distribution")
    axes[1].set_xlabel("Word Count")
    axes[1].set_ylabel("Frequency")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "length_distributions.png"), dpi=150)
    plt.close(fig)


def vectorize_text(X_train, X_test, max_features=5000):
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    return X_train_tfidf, X_test_tfidf, vectorizer


def train_and_evaluate(X_train, X_test, y_train, y_test, output_dir):
    models = {
        "Naive Bayes": MultinomialNB(alpha=1.0),
        "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0),
        "Linear SVM": LinearSVC(max_iter=2000, C=1.0),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }

    results = {}

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        acc = accuracy_score(y_test, predictions)
        prec = precision_score(y_test, predictions)
        rec = recall_score(y_test, predictions)
        f1 = f1_score(y_test, predictions)
        cm = confusion_matrix(y_test, predictions)

        results[name] = {
            "model": model,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "confusion_matrix": cm,
            "predictions": predictions,
        }

        print(f"  Accuracy:  {acc:.4f}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall:    {rec:.4f}")
        print(f"  F1 Score:  {f1:.4f}")
        print()

    plot_results(results, y_test, output_dir)
    return results


def plot_results(results, y_test, output_dir):
    model_names = list(results.keys())
    accuracies = [results[m]["accuracy"] for m in model_names]
    precisions = [results[m]["precision"] for m in model_names]
    recalls = [results[m]["recall"] for m in model_names]
    f1_scores = [results[m]["f1_score"] for m in model_names]

    x = np.arange(len(model_names))
    width = 0.2

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - 1.5 * width, accuracies, width, label="Accuracy", color="#3498db")
    ax.bar(x - 0.5 * width, precisions, width, label="Precision", color="#2ecc71")
    ax.bar(x + 0.5 * width, recalls, width, label="Recall", color="#e67e22")
    ax.bar(x + 1.5 * width, f1_scores, width, label="F1 Score", color="#9b59b6")

    ax.set_ylabel("Score")
    ax.set_title("Model Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=15)
    ax.legend()
    ax.set_ylim(0.8, 1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "model_comparison.png"), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()

    for idx, name in enumerate(model_names):
        cm = results[name]["confusion_matrix"]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=axes[idx],
            xticklabels=["Ham", "Spam"],
            yticklabels=["Ham", "Spam"],
        )
        axes[idx].set_title(name)
        axes[idx].set_xlabel("Predicted")
        axes[idx].set_ylabel("Actual")

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "confusion_matrices.png"), dpi=150)
    plt.close(fig)


def select_best_model(results):
    best_name = max(results, key=lambda k: results[k]["f1_score"])
    print(f"Best model: {best_name} (F1 = {results[best_name]['f1_score']:.4f})")
    return best_name, results[best_name]["model"]


def save_model(model, vectorizer, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "model.pkl"), "wb") as f:
        pickle.dump(model, f)
    with open(os.path.join(output_dir, "vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)
    print(f"Model and vectorizer saved to {output_dir}")


def predict_message(message, model, vectorizer):
    cleaned = clean_text(message)
    cleaned = remove_stopwords(cleaned)
    cleaned = apply_stemming(cleaned)
    features = vectorizer.transform([cleaned])
    prediction = model.predict(features)[0]
    label = "spam" if prediction == 1 else "ham"
    return label


def main():
    dataset_path = "spam.csv"
    output_dir = "output"

    if not os.path.exists(dataset_path):
        print(f"Dataset not found at {dataset_path}")
        print("Download the SMS Spam Collection from Kaggle and place spam.csv here.")
        return

    print("Loading dataset...")
    df = load_dataset(dataset_path)

    print("Adding feature columns...")
    df = add_feature_columns(df)

    print("Exploring dataset...")
    explore_dataset(df, output_dir)

    print("Preprocessing messages...")
    df = preprocess_messages(df)

    X = df["cleaned"]
    y = df["label_encoded"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training set size: {len(X_train)}")
    print(f"Test set size:     {len(X_test)}")
    print()

    print("Vectorizing text with TF-IDF...")
    X_train_tfidf, X_test_tfidf, vectorizer = vectorize_text(X_train, X_test)

    print("Training and evaluating models...\n")
    results = train_and_evaluate(X_train_tfidf, X_test_tfidf, y_train, y_test, output_dir)

    best_name, best_model = select_best_model(results)

    save_model(best_model, vectorizer, output_dir)

    print("\nTesting with sample messages:\n")
    test_messages = [
        "Hey, are you coming to the party tonight?",
        "WINNER! You have been selected for a free prize worth $1000. Call now!",
        "Can you pick up some milk on your way home?",
        "Congratulations! Claim your FREE holiday by calling 08000 now",
        "Meeting is rescheduled to 3pm tomorrow",
        "URGENT! Your mobile number has won a cash prize. Text WIN to 80800",
    ]

    for msg in test_messages:
        result = predict_message(msg, best_model, vectorizer)
        print(f"  [{result.upper():4s}]  {msg}")

    print("\nAll outputs saved to:", output_dir)
    print("Done.")


if __name__ == "__main__":
    main()
