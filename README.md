# SMS Spam Detection

A machine learning project that classifies SMS messages as spam or ham (legitimate) using natural language processing techniques and multiple classification algorithms. Includes a web interface for real-time message classification.

## Dataset

The project uses the [SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) from Kaggle. Download `spam.csv` and place it in the project root directory.

## Project Structure

```
sms_spam_detection/
    spam_classifier.py       Training pipeline - preprocesses data, trains models, saves the best one
    app.py                   Flask web server for the detection UI
    templates/
        index.html           Single page web interface
    spam.csv                 Dataset (download from Kaggle)
    output/                  Generated after training
        label_distribution.png
        length_distributions.png
        model_comparison.png
        confusion_matrices.png
        model.pkl
        vectorizer.pkl
    SMS_Spam_Classification_Report.docx   Project report
    requirements.txt         Python dependencies
```

## Setup

1. Install the required packages:

```
pip install -r requirements.txt
```

2. Download the SMS Spam Collection dataset from Kaggle and place `spam.csv` in the project root.

3. Train the models:

```
python spam_classifier.py
```

This will preprocess the messages, train four different classifiers (Naive Bayes, Logistic Regression, Linear SVM, Random Forest), compare their performance, and save the best model.

4. Start the web app:

```
python app.py
```

Open `http://127.0.0.1:5000` in your browser to use the spam detector.

## How It Works

The pipeline follows these steps:

1. Load and parse the CSV dataset
2. Clean the text by removing URLs, numbers, punctuation, and converting to lowercase
3. Remove common English stopwords using NLTK
4. Apply Porter Stemming to reduce words to root forms
5. Convert preprocessed text to numerical features using TF-IDF vectorization with unigrams and bigrams
6. Train four classifiers and evaluate each using accuracy, precision, recall, and F1 score
7. Save the best performing model for the web app to use

## Models Trained

- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Machine
- Random Forest Classifier

The Linear SVM achieved the best F1 score and is used in the web interface.

## Web Interface

The web app provides a simple interface where you can type or paste any SMS message and get an instant spam/ham classification with a confidence score. It also shows the preprocessed version of your text so you can see what the model actually works with.
