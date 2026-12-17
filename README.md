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

The project compares three machine-learning algorithms using TF-IDF text features:

1. Multinomial Naive Bayes
2. Logistic Regression
3. Linear Support Vector Machine (Linear SVM)

It also compares unigram features with unigram and bigram features.

## 2. Project Objectives

- Understand and apply Natural Language Processing.
- Explore and prepare a movie-review dataset.
- Clean and preprocess review text.
- Convert text into numerical features using TF-IDF.
- Train and compare three machine-learning algorithms.
- Evaluate model performance using classification metrics.
- Analyze incorrectly classified reviews.
- Build a model that predicts sentiment from new movie reviews.

## 3. Dataset

This project uses the **IMDb Large Movie Review Dataset**, introduced by Maas et al. (2011).

Dataset source:

https://ai.stanford.edu/~amaas/data/sentiment/

Direct download:

https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz

Dataset information:

- Total labeled reviews: 50,000
- Positive reviews: 25,000
- Negative reviews: 25,000
- Training partition: 25,000 reviews
- Testing partition: 25,000 reviews
- Classification type: Binary classification

The dataset also contains unlabeled reviews, which are not required for this supervised learning project.

### Dataset Structure

After extracting the downloaded archive, the dataset should contain:

```text
aclImdb/
├── train/
│   ├── pos/
│   └── neg/
├── test/
│   ├── pos/
│   └── neg/
└── README
```

Each text file contains one movie review.

The project will load the reviews and assign their sentiment labels based on their folder names.

**Note:** Do not upload the complete raw dataset to GitHub unless redistribution is permitted. Keep the dataset locally and document its source.

## 4. Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| scikit-learn | Machine learning and text vectorization |
| Matplotlib | Data visualization |
| Seaborn | Confusion matrix visualization |
| joblib | Saving and loading trained models |

## 5. Machine Learning Models

The project compares three algorithms.

### 5.1 Multinomial Naive Bayes

A probabilistic machine-learning algorithm commonly used for text classification.

### 5.2 Logistic Regression

A supervised learning algorithm used to classify reviews based on their numerical text features.

### 5.3 Linear Support Vector Machine

A classification algorithm that learns a decision boundary to separate positive and negative reviews.

### TF-IDF Feature Experiments

Each model will be tested using two configurations:

- Unigrams: individual words.
- Unigrams and bigrams: individual words and two-word combinations.

This produces six experiments in total.

## 6. Model Evaluation

The models will be evaluated using:

- **Accuracy:** Percentage of correctly classified reviews.
- **Precision:** How many predictions for a class are correct.
- **Recall:** How many actual examples of a class are correctly identified.
- **F1-score:** A balance between precision and recall.
- **Confusion Matrix:** Shows correct and incorrect predictions.

The best model will be selected using the actual experimental results.

## 7. Project Structure

```text
movie-review-sentiment-analysis/
│
├── dataset/
│   ├── raw/
│   └── processed/
│       └── cleaned_reviews.csv
│
├── src/
│   ├── data_exploration.py
│   ├── data_processing.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── models/
│   └── best_model.joblib
│
├── results/
│   ├── model_comparison.csv
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   ├── error_analysis.csv
│   └── predictions.txt
│
├── README.md
├── project_paper.md
├── requirements.txt
└── .gitignore
```

## 8. Installation

### Requirements

- Python 3.12 recommended
- Git
- Windows, Linux, or macOS
- IMDb dataset downloaded and extracted

### Step 1: Clone the Repository

```bash
git clone https://github.com/maajid7ahmed/movie-review-sentiment-analysis.git

cd movie-review-sentiment-analysis
```

### Step 2: Create a Virtual Environment

For Windows PowerShell:

```powershell
py -3.12 -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

Create a `requirements.txt` file containing:

```text
numpy>=1.26,<2.0
pandas>=2.2
scikit-learn>=1.5
matplotlib>=3.8
seaborn>=0.13
joblib>=1.4
```

Install the packages:

```powershell
python -m pip install --upgrade pip

pip install -r requirements.txt
```

## 9. Project Workflow

The project follows these main steps:

1. Download and explore the IMDb dataset.
2. Load positive and negative reviews.
3. Check missing values and duplicate reviews.
4. Clean and preprocess the text.
5. Split the dataset into training and testing sets.
6. Convert text into numerical features using TF-IDF.
7. Train the three machine-learning models.
8. Compare model performance.
9. Select and save the best model.
10. Evaluate the selected model.
11. Analyze incorrect predictions.
12. Test the model using new movie reviews.

The TF-IDF vectorizer must be fitted using training data only. The test data must remain separate from model training and tuning.

## 10. Results

The following table will be completed after running the experiments.

| Model | Features | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|---|
| Naive Bayes | Unigrams | Pending | Pending | Pending | Pending |
| Naive Bayes | Unigrams + Bigrams | Pending | Pending | Pending | Pending |
| Logistic Regression | Unigrams | Pending | Pending | Pending | Pending |
| Logistic Regression | Unigrams + Bigrams | Pending | Pending | Pending | Pending |
| Linear SVM | Unigrams | Pending | Pending | Pending | Pending |
| Linear SVM | Unigrams + Bigrams | Pending | Pending | Pending | Pending |

The final report will identify the best model based on the measured results.

## 11. References

Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). *Learning Word Vectors for Sentiment Analysis*. Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies.

https://aclanthology.org/P11-1015/

Stanford AI Lab. *Large Movie Review Dataset*.

https://ai.stanford.edu/~amaas/data/sentiment/

## 12. Author

**Student:** Abdullahi Ahmed Mohamed

**Project:** Movie Review Sentiment Analysis Using NLP