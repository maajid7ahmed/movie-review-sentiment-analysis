
# Lesson 6 — Sentiment Analysis
# Project 3: Movie Review Sentiment Classification
# Predict whether an IMDb movie review is positive or negative.
# Uses TF-IDF + Logistic Regression + Ridge Classifier.
#
# Run first:
# python src/data_processing.py
#
# Then run:
# python src/movie-sentiment-analysis.py
#
# Saves trained models to models/ and results to results/.

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "dataset" / "clean_movie_reviews.csv"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
RANDOM_STATE = 42

MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


class Tee:
    """Send printed output to both the screen and a text file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


results_file = open(RESULTS_DIR / "results.txt", "w", encoding="utf-8")
sys.stdout = Tee(sys.__stdout__, results_file)

# --------------------------------
# 1) Load the clean dataset
# The preprocessing script already removed missing values,
# normalized labels, decoded HTML and removed duplicates.
# One row = one movie review with a positive or negative label.
# --------------------------------
df = pd.read_csv(DATA_PATH)

print("\n=== 1) LOAD THE CLEAN DATASET ===")
print("Rows:", len(df), "| Columns:", df.columns.tolist())
print("Missing text:", df["text"].isna().sum())
print("Missing labels:", df["label"].isna().sum())
print("Duplicate text:", df["text"].duplicated().sum())
print("Median words per review:", df["text"].str.split().str.len().median())

print("\nLabel distribution:")
print(df["label"].value_counts())

print("\nExample positive review:")
print(df[df["label"] == "positive"]["text"].iloc[0][:300])

print("\nExample negative review:")
print(df[df["label"] == "negative"]["text"].iloc[0][:300])

# --------------------------------
# 2) The target: classification or regression?
# We predict a CATEGORY, not a numerical score.
#
# Classification:
#   positive = the reviewer liked the movie
#   negative = the reviewer disliked the movie
#
# Regression predicts a number, but our IMDb dataset
# contains sentiment categories instead of review scores.
# --------------------------------
print("\n=== 2) THE TARGET: SENTIMENT CLASSIFICATION ===")
print("Sentiment classes:", df["label"].unique().tolist())
print("Number of classes:", df["label"].nunique())

print("\nClass percentages:")
print((df["label"].value_counts(normalize=True) * 100).round(2))

# --------------------------------
# 3) Train/test split
# 70% training data and 30% testing data.
# stratify keeps the positive/negative proportions
# approximately equal in both datasets.
# --------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["label"],
    test_size=0.3,
    random_state=RANDOM_STATE,
    stratify=df["label"]
)

print("\n=== 3) TRAIN/TEST SPLIT ===")
print("Training reviews:", len(X_train))
print("Test reviews:", len(X_test))

print("Training labels:")
print(y_train.value_counts())

print("\nTest labels:")
print(y_test.value_counts())

# --------------------------------
# 4) Baseline: always predict the majority class
#
# A baseline is a simple model used for comparison.
# DummyClassifier always predicts the most common class.
# A useful machine learning model should perform
# better than this baseline.
# --------------------------------
baseline_model = DummyClassifier(strategy="most_frequent")
baseline_model.fit(X_train, y_train)

baseline_predictions = baseline_model.predict(X_test)

print("\n=== 4) BASELINE: ALWAYS PREDICT THE MAJORITY CLASS ===")
print("Majority class:", baseline_model.classes_[
    np.argmax(baseline_model.class_prior_)
])
print("Accuracy:", round(accuracy_score(y_test, baseline_predictions), 3))
print("F1-score:", round(f1_score(
    y_test, baseline_predictions, pos_label="positive"
), 3))

# --------------------------------
# 5) TF-IDF + Logistic Regression
#
# TF-IDF converts words into numerical features.
# ngram_range=(1, 2) learns single words and two-word phrases.
# min_df=2 ignores words appearing in only one training review.
#
# Logistic Regression learns patterns that distinguish
# positive reviews from negative reviews.
# --------------------------------
logistic_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2
    )),
    ("model", LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE
    )),
])

logistic_model.fit(X_train, y_train)
logistic_predictions = logistic_model.predict(X_test)

print("\n=== 5) TF-IDF + LOGISTIC REGRESSION ===")
print(
    "Vocabulary size learned from training text:",
    len(logistic_model.named_steps["tfidf"].vocabulary_)
)

print("Training accuracy:", round(
    accuracy_score(y_train, logistic_model.predict(X_train)), 3
))
print("Test accuracy:", round(
    accuracy_score(y_test, logistic_predictions), 3
))
print("Test precision:", round(
    precision_score(y_test, logistic_predictions,
                    pos_label="positive", zero_division=0), 3
))
print("Test recall:", round(
    recall_score(y_test, logistic_predictions,
                 pos_label="positive", zero_division=0), 3
))
print("Test F1-score:", round(
    f1_score(y_test, logistic_predictions,
             pos_label="positive", zero_division=0), 3
))

# --------------------------------
# 6) TF-IDF + Ridge Classifier
#
# Ridge Classifier uses regularization to control
# large feature weights and reduce overfitting.
#
# We compare its performance with Logistic Regression.
# --------------------------------
ridge_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2
    )),
    ("model", RidgeClassifier()),
])

ridge_model.fit(X_train, y_train)
ridge_predictions = ridge_model.predict(X_test)

print("\n=== 6) TF-IDF + RIDGE CLASSIFIER ===")

print("Training accuracy:", round(
    accuracy_score(y_train, ridge_model.predict(X_train)), 3
))
print("Test accuracy:", round(
    accuracy_score(y_test, ridge_predictions), 3
))
print("Test precision:", round(
    precision_score(y_test, ridge_predictions,
                    pos_label="positive", zero_division=0), 3
))
print("Test recall:", round(
    recall_score(y_test, ridge_predictions,
                 pos_label="positive", zero_division=0), 3
))
print("Test F1-score:", round(
    f1_score(y_test, ridge_predictions,
             pos_label="positive", zero_division=0), 3
))

# --------------------------------
# 7) Compare the models
#
# Accuracy = percentage of correct predictions.
# Precision = how many predicted positive reviews were correct.
# Recall = how many actual positive reviews were found.
# F1-score = balance between precision and recall.
#
# Higher values are generally better.
# --------------------------------
comparison = pd.DataFrame({
    "Model": [
        "Majority Baseline",
        "Logistic Regression",
        "Ridge Classifier"
    ],
    "Accuracy": [
        accuracy_score(y_test, baseline_predictions),
        accuracy_score(y_test, logistic_predictions),
        accuracy_score(y_test, ridge_predictions)
    ],
    "Precision": [
        precision_score(y_test, baseline_predictions,
                        pos_label="positive", zero_division=0),
        precision_score(y_test, logistic_predictions,
                        pos_label="positive", zero_division=0),
        precision_score(y_test, ridge_predictions,
                        pos_label="positive", zero_division=0)
    ],
    "Recall": [
        recall_score(y_test, baseline_predictions,
                     pos_label="positive", zero_division=0),
        recall_score(y_test, logistic_predictions,
                     pos_label="positive", zero_division=0),
        recall_score(y_test, ridge_predictions,
                     pos_label="positive", zero_division=0)
    ],
    "F1-score": [
        f1_score(y_test, baseline_predictions,
                 pos_label="positive", zero_division=0),
        f1_score(y_test, logistic_predictions,
                 pos_label="positive", zero_division=0),
        f1_score(y_test, ridge_predictions,
                 pos_label="positive", zero_division=0)
    ]
})

print("\n=== 7) MODEL COMPARISON ===")
print(comparison.round(3).to_string(index=False))

# --------------------------------
# 8) Classification reports and confusion matrices
#
# A confusion matrix shows:
# True Positive: correctly predicted positive.
# True Negative: correctly predicted negative.
# False Positive: negative review predicted positive.
# False Negative: positive review predicted negative.
# --------------------------------
print("\n=== 8) CLASSIFICATION REPORTS ===")

print("\nLOGISTIC REGRESSION:")
print(classification_report(
    y_test,
    logistic_predictions,
    labels=["negative", "positive"],
    zero_division=0
))

print("Logistic Regression Confusion Matrix:")
print(confusion_matrix(
    y_test,
    logistic_predictions,
    labels=["negative", "positive"]
))

print("\nRIDGE CLASSIFIER:")
print(classification_report(
    y_test,
    ridge_predictions,
    labels=["negative", "positive"],
    zero_division=0
))

print("Ridge Classifier Confusion Matrix:")
print(confusion_matrix(
    y_test,
    ridge_predictions,
    labels=["negative", "positive"]
))

# --------------------------------
# 9) Negation: why we keep stopwords
#
# Words like "not", "no" and "never" are important.
# Removing them can change the meaning of a review.
#
# Example:
# "The movie was not good"
# Removing "not" leaves "movie good".
#
# We train Logistic Regression again with stopword removal
# and compare it with the model that keeps stopwords.
# --------------------------------
stopword_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        stop_words="english"
    )),
    ("model", LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE
    )),
])

stopword_model.fit(X_train, y_train)
stopword_predictions = stopword_model.predict(X_test)

print("\n=== 9) NEGATION: WITH AND WITHOUT STOPWORD REMOVAL ===")

print("Stopwords kept:")
print("Accuracy:", round(
    accuracy_score(y_test, logistic_predictions), 3
))
print("F1-score:", round(
    f1_score(y_test, logistic_predictions,
             pos_label="positive", zero_division=0), 3
))

print("\nStopwords removed:")
print("Accuracy:", round(
    accuracy_score(y_test, stopword_predictions), 3
))
print("F1-score:", round(
    f1_score(y_test, stopword_predictions,
             pos_label="positive", zero_division=0), 3
))

for review in [
    "The movie was not good",
    "The movie was very good",
    "I did not enjoy this film",
    "I really enjoyed this film"
]:
    print("\nReview:", review)
    print("  Stopwords kept:", logistic_model.predict([review])[0])
    print("  Stopwords removed:", stopword_model.predict([review])[0])

# --------------------------------
# 10) What the model learned
#
# Each word or phrase receives a weight.
# Positive weights support positive sentiment.
# Negative weights support negative sentiment.
#
# We use Logistic Regression to inspect these weights.
# --------------------------------
feature_names = logistic_model.named_steps[
    "tfidf"
].get_feature_names_out()

weights = logistic_model.named_steps["model"].coef_[0]

order = weights.argsort()

print("\n=== 10) WHAT THE MODEL LEARNED ===")

print("Top 10 words/phrases supporting negative sentiment:")
print(feature_names[order[:10]].tolist())

print("\nTop 10 words/phrases supporting positive sentiment:")
print(feature_names[order[-10:][::-1]].tolist())

# --------------------------------
# 11) Error analysis: where is the model wrong?
#
# We compare actual labels with predicted labels.
# Incorrect predictions help us understand model weaknesses.
# Some reviews contain mixed opinions, sarcasm or complex language.
# --------------------------------
results = pd.DataFrame({
    "text": X_test,
    "true": y_test,
    "predicted": logistic_predictions
})

results["correct"] = results["true"] == results["predicted"]

print("\n=== 11) ERROR ANALYSIS ===")

print("Correct predictions:", results["correct"].sum())
print("Incorrect predictions:", (~results["correct"]).sum())

print("\nAccuracy by actual sentiment:")
print(
    results.groupby("true")["correct"]
    .mean()
    .mul(100)
    .round(2)
)

print("\nThree incorrectly predicted reviews:")

for index, row in results[~results["correct"]].head(3).iterrows():
    print("\nActual:", row["true"])
    print("Predicted:", row["predicted"])
    print("Review:", row["text"][:300])

# --------------------------------
# 12) New reviews
#
# Test the trained model on reviews it has never seen.
# The model predicts positive or negative sentiment.
# --------------------------------
new_reviews = [
    "This was one of the best movies I have ever watched. Excellent acting and story.",
    "The movie was boring and terrible. I wasted my time watching it.",
    "The film was interesting and the actors performed brilliantly.",
    "I did not enjoy this movie. The story was weak and the acting was poor.",
    "The movie was not bad, but it was not very impressive either."
]

print("\n=== 12) NEW MOVIE REVIEWS ===")

for review in new_reviews:
    prediction = logistic_model.predict([review])[0]
    probabilities = logistic_model.predict_proba([review])[0]

    classes = logistic_model.named_steps["model"].classes_
    confidence = probabilities[np.where(classes == prediction)[0][0]]

    print("\nReview:", review)
    print("Predicted sentiment:", prediction)
    print("Prediction confidence:", round(confidence * 100, 2), "%")

# --------------------------------
# 13) Save the trained models and the comparison table
# Each file holds the full pipeline (TF-IDF + model).
# --------------------------------
print("\n=== 13) SAVE MODELS AND RESULTS ===")

for name, model in {
    "logistic_regression": logistic_model,
    "ridge_classifier": ridge_model,
    "logistic_regression_no_stopwords": stopword_model,
}.items():
    joblib.dump(model, MODELS_DIR / f"{name}.joblib", compress=3)
    print(f"Saved: models/{name}.joblib")

(RESULTS_DIR / "model_comparison.txt").write_text(
    comparison.round(3).to_string(index=False) + "\n", encoding="utf-8"
)
print("Saved: results/model_comparison.txt")
print("Saved: results/results.txt")

print("\n=== SENTIMENT ANALYSIS COMPLETED ===")

sys.stdout = sys.__stdout__
results_file.close()
