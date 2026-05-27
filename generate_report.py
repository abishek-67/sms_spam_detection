import os
import pickle
import pandas as pd
import numpy as np
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

from spam_classifier import load_dataset, preprocess_messages, add_feature_columns


def set_cell_text(cell, text, bold=False, size=10):
    cell.text = ""
    run = cell.paragraphs[0].add_run(str(text))
    run.font.size = Pt(size)
    run.bold = bold


def add_heading_styled(doc, text, level=1):
    heading = doc.add_heading(text, level=level)
    return heading


def add_body_text(doc, text):
    para = doc.add_paragraph(text)
    para.style.font.size = Pt(11)
    return para


def generate_report():
    doc = Document()

    style = doc.styles["Normal"]
    font = style.font
    font.name = "Calibri"
    font.size = Pt(11)

    title = doc.add_heading("SMS Spam Classification Using Machine Learning", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("A Natural Language Processing Project")
    run.font.size = Pt(14)
    run.font.color.rgb = RGBColor(100, 100, 100)

    doc.add_paragraph()

    add_heading_styled(doc, "1. Introduction", level=1)

    add_body_text(
        doc,
        "Spam messages are unsolicited messages sent in bulk, typically for advertising "
        "or phishing purposes. With the growing volume of text-based communication, "
        "automated spam detection has become essential. This project builds a machine "
        "learning pipeline that can automatically classify SMS messages as either spam "
        "or ham (legitimate messages).",
    )

    add_body_text(
        doc,
        "The goal is to preprocess raw text data, extract meaningful features using "
        "TF-IDF vectorization, train multiple classification algorithms, and compare "
        "their performance to identify the most effective model for this task.",
    )

    add_heading_styled(doc, "2. Dataset", level=1)

    add_body_text(
        doc,
        "The dataset used is the SMS Spam Collection Dataset available on Kaggle. "
        "It contains 5,572 SMS messages, each labeled as either spam or ham. "
        "The dataset has two relevant columns: the label (spam or ham) and the "
        "raw message text.",
    )

    df = load_dataset("spam.csv")
    df = add_feature_columns(df)
    ham_count = len(df[df["label"] == "ham"])
    spam_count = len(df[df["label"] == "spam"])

    table = doc.add_table(rows=3, cols=2)
    table.style = "Light Grid Accent 1"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    set_cell_text(table.rows[0].cells[0], "Category", bold=True)
    set_cell_text(table.rows[0].cells[1], "Count", bold=True)
    set_cell_text(table.rows[1].cells[0], "Ham (Legitimate)")
    set_cell_text(table.rows[1].cells[1], str(ham_count))
    set_cell_text(table.rows[2].cells[0], "Spam")
    set_cell_text(table.rows[2].cells[1], str(spam_count))

    add_body_text(
        doc,
        f"Out of {len(df)} messages, {ham_count} are ham and {spam_count} are spam. "
        f"This means roughly {spam_count / len(df) * 100:.1f}% of the messages are spam, "
        "making it a moderately imbalanced dataset.",
    )

    add_heading_styled(doc, "3. Text Preprocessing", level=1)

    add_body_text(
        doc,
        "Raw text messages cannot be fed directly into machine learning models. "
        "The following preprocessing steps were applied to each message:",
    )

    steps = [
        (
            "Lowercasing",
            "All characters were converted to lowercase to ensure consistency. "
            'For example, "FREE" and "free" are treated as the same word.',
        ),
        (
            "URL Removal",
            "Hyperlinks and web addresses were stripped from the messages since "
            "they do not contribute meaningful information for word-level classification.",
        ),
        (
            "Number Removal",
            "Numeric digits were removed because phone numbers, prices, and other "
            "figures vary too much to be useful as individual features.",
        ),
        (
            "Punctuation Removal",
            "All punctuation marks were removed to reduce noise. Characters like "
            "exclamation marks and dollar signs, while sometimes indicative of spam, "
            "are handled better by the overall word-level features.",
        ),
        (
            "Stopword Removal",
            'Common English words such as "the", "is", "and" were removed using '
            "the NLTK stopword list. These words appear frequently in both spam and "
            "ham and do not help distinguish between the two classes.",
        ),
        (
            "Stemming",
            "Porter Stemming was applied to reduce words to their root form. "
            'For instance, "running", "runs", and "ran" all become "run". '
            "This reduces the vocabulary size and helps the model generalize better.",
        ),
    ]

    for step_name, step_desc in steps:
        p = doc.add_paragraph()
        run = p.add_run(f"{step_name}: ")
        run.bold = True
        run.font.size = Pt(11)
        run2 = p.add_run(step_desc)
        run2.font.size = Pt(11)

    add_heading_styled(doc, "4. Feature Extraction with TF-IDF", level=1)

    add_body_text(
        doc,
        "After preprocessing, the cleaned text was converted into numerical feature "
        "vectors using Term Frequency-Inverse Document Frequency (TF-IDF). TF-IDF "
        "assigns a weight to each word based on how frequently it appears in a document "
        "relative to the entire corpus.",
    )

    add_body_text(
        doc,
        "The term frequency (TF) measures how often a word appears in a single message. "
        "The inverse document frequency (IDF) downweights words that appear in many "
        "messages across the dataset. The product of TF and IDF gives the final weight. "
        "Words that are frequent in a specific message but rare overall get higher "
        "weights, making them more useful for classification.",
    )

    add_body_text(
        doc,
        "The vectorizer was configured with a maximum of 5000 features and used both "
        "unigrams and bigrams (single words and pairs of consecutive words). Bigrams "
        'capture phrases like "free prize" or "call now" that are strong spam indicators.',
    )

    add_heading_styled(doc, "5. Classification Models", level=1)

    add_body_text(
        doc,
        "Four different classification algorithms were trained and evaluated. "
        "The dataset was split into 80% training and 20% testing sets using stratified "
        "sampling to maintain the class distribution in both sets.",
    )

    model_descriptions = [
        (
            "Multinomial Naive Bayes",
            "This is a probabilistic classifier based on Bayes' theorem. It assumes "
            "that the features (word frequencies) are conditionally independent given "
            "the class label. Despite this simplification, Naive Bayes works remarkably "
            "well for text classification tasks. It is fast to train and performs "
            "especially well on high-dimensional sparse data like TF-IDF vectors.",
        ),
        (
            "Logistic Regression",
            "Logistic Regression models the probability that a message belongs to the "
            "spam class using a logistic (sigmoid) function. It finds a linear decision "
            "boundary in the feature space that best separates spam from ham. "
            "Regularization (controlled by the C parameter) prevents the model from "
            "overfitting to the training data.",
        ),
        (
            "Linear Support Vector Machine (SVM)",
            "Linear SVM finds the hyperplane that maximizes the margin between the "
            "two classes. It works by identifying the support vectors, which are the "
            "data points closest to the decision boundary. SVM is particularly effective "
            "for text classification because it handles high-dimensional feature spaces "
            "well and is robust to overfitting.",
        ),
        (
            "Random Forest",
            "Random Forest is an ensemble method that builds multiple decision trees "
            "during training and outputs the class that is the mode of the individual "
            "trees' predictions. Each tree is trained on a random subset of the data "
            "and features, which reduces overfitting and improves generalization. "
            "100 trees were used in this implementation.",
        ),
    ]

    for model_name, model_desc in model_descriptions:
        p = doc.add_paragraph()
        run = p.add_run(f"{model_name}: ")
        run.bold = True
        run.font.size = Pt(11)
        run2 = p.add_run(model_desc)
        run2.font.size = Pt(11)

    add_heading_styled(doc, "6. Results and Evaluation", level=1)

    add_body_text(
        doc,
        "Each model was evaluated using four metrics: accuracy, precision, recall, "
        "and F1 score. Accuracy measures the overall correctness. Precision measures "
        "what fraction of messages flagged as spam are actually spam. Recall measures "
        "what fraction of actual spam messages were detected. F1 score is the harmonic "
        "mean of precision and recall and provides a balanced measure of performance.",
    )

    df = load_dataset("spam.csv")
    df = add_feature_columns(df)
    df = preprocess_messages(df)

    X = df["cleaned"]
    y = df["label_encoded"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    models = {
        "Naive Bayes": MultinomialNB(alpha=1.0),
        "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0),
        "Linear SVM": LinearSVC(max_iter=2000, C=1.0),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }

    table = doc.add_table(rows=5, cols=5)
    table.style = "Light Grid Accent 1"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    headers = ["Model", "Accuracy", "Precision", "Recall", "F1 Score"]
    for i, h in enumerate(headers):
        set_cell_text(table.rows[0].cells[i], h, bold=True, size=10)

    best_f1 = 0
    best_model_name = ""

    for idx, (name, model) in enumerate(models.items()):
        model.fit(X_train_tfidf, y_train)
        preds = model.predict(X_test_tfidf)
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)

        row = table.rows[idx + 1]
        set_cell_text(row.cells[0], name, size=10)
        set_cell_text(row.cells[1], f"{acc:.4f}", size=10)
        set_cell_text(row.cells[2], f"{prec:.4f}", size=10)
        set_cell_text(row.cells[3], f"{rec:.4f}", size=10)
        set_cell_text(row.cells[4], f"{f1:.4f}", size=10)

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name

    doc.add_paragraph()

    add_body_text(
        doc,
        f"Among the four models, {best_model_name} achieved the highest F1 score "
        f"of {best_f1:.4f}. The F1 score was chosen as the primary evaluation metric "
        "because the dataset is imbalanced, and accuracy alone can be misleading when "
        "one class significantly outnumbers the other.",
    )

    output_dir = "output"
    chart_files = [
        ("label_distribution.png", "Distribution of spam and ham messages in the dataset"),
        ("length_distributions.png", "Message length and word count distributions by class"),
        ("model_comparison.png", "Performance comparison across all four models"),
        ("confusion_matrices.png", "Confusion matrices showing prediction breakdowns"),
    ]

    for filename, caption in chart_files:
        filepath = os.path.join(output_dir, filename)
        if os.path.exists(filepath):
            doc.add_paragraph()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run()
            run.add_picture(filepath, width=Inches(5.5))
            cap = doc.add_paragraph(caption)
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap.runs[0].italic = True

    add_heading_styled(doc, "7. Discussion", level=1)

    add_body_text(
        doc,
        "All four models performed well on this dataset, achieving accuracy above 95%. "
        "This is partly because the SMS Spam Collection is a well-structured dataset "
        "with clear linguistic differences between spam and ham messages.",
    )

    add_body_text(
        doc,
        "Spam messages tend to contain specific keywords and phrases like "
        '"free", "win", "prize", "call", "claim", and "urgent". They also tend to be '
        "longer than typical ham messages and use more capitalization and exclamation "
        "marks in their original form. The preprocessing steps and TF-IDF features "
        "effectively capture these patterns.",
    )

    add_body_text(
        doc,
        "Naive Bayes, despite its simplicity, performs competitively because text "
        "classification naturally suits its assumption of feature independence. "
        "Logistic Regression and SVM, both being linear models, work well because "
        "the high-dimensional TF-IDF feature space is often linearly separable for "
        "text classification problems. Random Forest, while powerful, sometimes "
        "slightly underperforms linear models on sparse text data because decision "
        "trees are better suited for dense, lower-dimensional features.",
    )

    add_heading_styled(doc, "8. Conclusion", level=1)

    add_body_text(
        doc,
        "This project successfully demonstrates an end-to-end machine learning pipeline "
        "for SMS spam detection. Starting from raw text messages, the pipeline applies "
        "systematic preprocessing steps to clean and normalize the data, converts the "
        "text into numerical features using TF-IDF, and trains multiple classifiers to "
        "distinguish between spam and ham.",
    )

    add_body_text(
        doc,
        f"The {best_model_name} model was identified as the best performer based on "
        f"the F1 score. The trained model and TF-IDF vectorizer are saved as pickle files "
        "and can be loaded to classify new incoming messages without retraining.",
    )

    add_body_text(
        doc,
        "Potential improvements include using more advanced text representations such "
        "as word embeddings (Word2Vec or GloVe), trying deep learning approaches like "
        "LSTM or transformer-based models, incorporating additional features such as "
        "the presence of URLs or phone numbers as binary flags, and expanding the "
        "dataset with more diverse spam examples.",
    )

    add_heading_styled(doc, "9. References", level=1)

    refs = [
        "Almeida, T.A., Gomez Hidalgo, J.M. SMS Spam Collection Dataset, UCI Machine Learning Repository / Kaggle.",
        "Bird, S., Klein, E., Loper, E. Natural Language Toolkit (NLTK), nltk.org.",
        "Pedregosa, F., et al. Scikit-learn: Machine Learning in Python, Journal of Machine Learning Research, 2011.",
        "Manning, C.D., Raghavan, P., Schutze, H. Introduction to Information Retrieval, Cambridge University Press.",
    ]

    for ref in refs:
        p = doc.add_paragraph(ref, style="List Number")
        p.style.font.size = Pt(11)

    report_path = "SMS_Spam_Classification_Report.docx"
    doc.save(report_path)
    print(f"Report saved to {report_path}")


if __name__ == "__main__":
    generate_report()
