# SMS Spam Classification

A machine learning project that classifies SMS messages as spam or ham (legitimate) using natural language processing techniques and multiple classification algorithms.

## Dataset

The project uses the [SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) from Kaggle. Download `spam.csv` and place it in the project root directory.

## Project Structure

```
Shnoor_nlp/
    spam_classifier.py       Main classification pipeline
    generate_report.py       Generates the Word document report
    requirements.txt         Python dependencies
    spam.csv                 Dataset (download from Kaggle)
    output/                  Generated charts and saved model
        label_distribution.png
        length_distributions.png
        model_comparison.png
        confusion_matrices.png
        model.pkl
        vectorizer.pkl
    SMS_Spam_Classification_Report.docx   Generated report
```

## Setup

1. Install the required packages:

```
pip install -r requirements.txt
```

2. Download the SMS Spam Collection dataset from Kaggle and place `spam.csv` in the project root.

3. Run the classifier:

```
python spam_classifier.py
```

4. Generate the Word document report:

```
python generate_report.py
```

## How It Works

The pipeline follows these steps:

1. Load and parse the CSV dataset
2. Clean the text by removing URLs, numbers, punctuation, and converting to lowercase
3. Remove common English stopwords using NLTK
4. Apply Porter Stemming to reduce words to root forms
5. Convert preprocessed text to numerical features using TF-IDF vectorization
6. Train four classifiers: Naive Bayes, Logistic Regression, Linear SVM, and Random Forest
7. Evaluate each model using accuracy, precision, recall, and F1 score
8. Save the best model for future use

## Models Used

- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Machine
- Random Forest Classifier
