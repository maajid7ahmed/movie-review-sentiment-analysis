# Movie Review Sentiment Analysis Using NLP

## 1. Project Overview

This project uses Natural Language Processing (NLP) and Machine Learning to classify movie reviews as **Positive** or **Negative**.

The system analyzes written movie reviews and predicts the sentiment expressed by the reviewer.

Examples:

| Movie Review | Sentiment |
|---|---|
| The movie was fantastic and entertaining. | Positive |
| The movie was boring and poorly directed. | Negative |
| I really enjoyed the story and acting. | Positive |

The project compares Logistic Regression and Ridge Classifier, using TF-IDF features, with a majority-class baseline.

## 2. Project Objectives

- Explore, clean and prepare a movie-review dataset.
- Convert text into numerical features using TF-IDF.
- Train, compare and save the models.
- Analyze incorrectly classified reviews.
- Predict sentiment for new movie reviews.

## 3. Dataset

**IMDB Dataset of 50K Movie Reviews**, a CSV version of the dataset by Maas et al. (2011).

Download: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

Place the file here:

```text
dataset/IMDB Dataset.csv
```

It has 50,000 reviews (25,000 positive, 25,000 negative) in the columns `review` and `sentiment`. Cleaning creates `dataset/clean_movie_reviews.csv` with 49,578 reviews. The CSV files are not stored in Git because of their size.

## 4. Technologies and Libraries

Python, pandas, NumPy, scikit-learn and joblib.

## 5. Models

- Majority-class baseline
- Logistic Regression
- Ridge Classifier
- Logistic Regression with English stopwords removed (for comparison)

The main models use unigrams and bigrams (`ngram_range=(1, 2)`, `min_df=2`), with a stratified 70/30 split and random seed 42.

## 6. Model Evaluation

The models will be evaluated using:

- **Accuracy:** Percentage of correctly classified reviews.
- **Precision:** How many predictions for a class are correct.
- **Recall:** How many actual examples of a class are correctly identified.
- **F1-score:** A balance between precision and recall.
- **Confusion Matrix:** Shows correct and incorrect predictions.

The models were compared by test accuracy and F1-score.

## 7. Project Structure

```text
movie-review-sentiment-analysis/
├── dataset/
│   ├── IMDB Dataset.csv
│   └── clean_movie_reviews.csv
├── src/
│   ├── data_processing.py
│   └── movie-sentiment-analysis.py
├── models/
│   ├── logistic_regression.joblib
│   ├── logistic_regression_no_stopwords.joblib
│   └── ridge_classifier.joblib
├── results/
│   ├── model_comparison.txt
│   └── results.txt
├── README.md
├── project_paper.md
├── requirements.txt
└── .gitignore
```

## 8. Installation

Requires Python 3.12 or newer. In Windows PowerShell:

```powershell
git clone https://github.com/maajid7ahmed/movie-review-sentiment-analysis.git
cd movie-review-sentiment-analysis
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 9. How to Run

```powershell
python src/data_processing.py
python src/movie-sentiment-analysis.py
```

The second script saves the models to `models/` and the results to `results/`.

To use a saved model:

```python
import joblib

model = joblib.load("models/ridge_classifier.joblib")
print(model.predict(["I really enjoyed this film"])[0])
```

Only load joblib files from a source you trust.

## 10. Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Majority Baseline | 0.502 | 0.502 | 1.000 | 0.668 |
| Logistic Regression | 0.901 | 0.888 | 0.918 | 0.903 |
| Ridge Classifier | **0.915** | **0.904** | **0.930** | **0.917** |

## 11. References

Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). *Learning Word Vectors for Sentiment Analysis*. Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies.

https://aclanthology.org/P11-1015/

Stanford AI Lab. *Large Movie Review Dataset*.

https://ai.stanford.edu/~amaas/data/sentiment/

## 12. Author

**Student:** Abdullahi Ahmed Mohamed

**Project:** Movie Review Sentiment Analysis Using NLP