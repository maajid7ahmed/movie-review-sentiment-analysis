# MOVIE REVIEW SENTIMENT ANALYSIS USING NATURAL LANGUAGE PROCESSING

**Student Name:** Abdullahi Ahmed Mohamed

**Project Title:** Movie Review Sentiment Analysis Using NLP

**Course:** NLP Bootcamp

**Submission Date:** 18 December 2026

---

# ABSTRACT

This project focuses on developing a machine-learning system that uses Natural Language Processing (NLP) to classify movie reviews as positive or negative.

Nowadays, people share their opinions about movies through online platforms. These reviews contain useful information about audience satisfaction and movie quality. However, manually reading and analyzing thousands of reviews can be time-consuming.

This project applies NLP techniques and machine-learning algorithms to automate the process of identifying the sentiment expressed in movie reviews.

The project uses the IMDB Dataset of 50K Movie Reviews, stored locally as `dataset/IMDB Dataset.csv`. After removing 422 duplicates, 49,578 reviews remain. Text preprocessing and Term Frequency–Inverse Document Frequency (TF-IDF) are used to prepare the reviews for machine learning.

Two machine-learning algorithms, Logistic Regression and Ridge Classifier, are compared with a majority-class baseline. Their performance is evaluated using accuracy, precision, recall, F1-score, and confusion matrices.

The Ridge Classifier performed best, with 91.5% test accuracy and an F1-score of 0.917, compared with 90.1% and 0.903 for Logistic Regression and 50.2% accuracy for the baseline.

**Keywords:** Natural Language Processing, Sentiment Analysis, Machine Learning, Text Classification, IMDb, TF-IDF.

---

# CHAPTER ONE: INTRODUCTION

## 1.1 Background of the Study

The internet has become an important platform where people share their opinions and experiences about different products and services. One common example is movie reviews, where viewers express their feelings about movies they have watched.

Movie reviews contain important information about audience satisfaction, acting, storytelling, directing, and overall movie quality.

However, when a movie receives thousands of reviews, it becomes difficult for people or organizations to manually read and understand all the opinions.

Natural Language Processing is a field of Artificial Intelligence that enables computers to process and analyze human language.

One important application of NLP is sentiment analysis. Sentiment analysis identifies whether a written opinion expresses a positive or negative feeling.

In this project, machine-learning algorithms are used to automatically classify movie reviews into two categories: positive and negative.

## 1.2 Problem Statement

Online movie platforms contain large amounts of written reviews from different users. These reviews provide useful information about people's opinions and experiences.

However, manually analyzing a large number of reviews requires considerable time and effort.

It is also difficult to consistently identify the overall opinion of users because people express their feelings using different words, sentences, and writing styles.

Therefore, there is a need for an automated system that can analyze movie reviews and classify them as positive or negative.

This project addresses the problem by developing a machine-learning system that uses Natural Language Processing techniques to perform sentiment classification.

## 1.3 Aim of the Study

The main aim of this project is to develop and evaluate a machine-learning system that uses Natural Language Processing to classify movie reviews as positive or negative.

## 1.4 Specific Objectives

The specific objectives are:

1. To understand and explore the IMDb movie-review dataset.
2. To clean and preprocess movie-review text.
3. To convert text into numerical features using TF-IDF.
4. To train two machine-learning classification algorithms and a baseline.
5. To compare the performance of the selected algorithms.
6. To evaluate the models using appropriate classification metrics.
7. To identify and analyze incorrectly classified reviews.
8. To develop a system that predicts sentiment from new movie reviews.

## 1.5 Research Questions

1. How can Natural Language Processing be used to classify movie reviews?
2. How do different machine-learning algorithms perform in movie-review sentiment classification?
3. Does removing English stopwords affect classification performance?
4. What types of movie reviews are difficult for the trained model to classify correctly?

## 1.6 Scope of the Study

This project focuses on sentiment analysis of English-language movie reviews.

The system classifies reviews into two categories:

- Positive
- Negative

The project uses the IMDb Large Movie Review Dataset and compares two traditional machine-learning algorithms with a majority-class baseline.

The project does not classify emotions such as happiness, anger, sadness, or fear. It focuses only on identifying positive and negative opinions.

## 1.7 Significance of the Study

This project is important because it demonstrates how Natural Language Processing and machine learning can be used to analyze written opinions automatically.

The system can help demonstrate how businesses and organizations may process large amounts of customer feedback more efficiently.

The project also provides practical experience in data preparation, text preprocessing, feature extraction, machine-learning training, model evaluation, and prediction.

---

# CHAPTER TWO: LITERATURE REVIEW

## 2.1 Introduction

This chapter explains the main concepts and technologies related to movie-review sentiment analysis.

It discusses Natural Language Processing, sentiment analysis, TF-IDF, and the machine-learning algorithms used in this project.

## 2.2 Natural Language Processing

Natural Language Processing is a branch of Artificial Intelligence that focuses on enabling computers to understand, process, and analyze human language.

NLP is used in different applications, including:

- Text classification
- Language translation
- Chatbots
- Speech recognition
- Sentiment analysis
- Text summarization

In this project, NLP techniques are used to process movie reviews and prepare them for machine-learning classification.

## 2.3 Sentiment Analysis

Sentiment analysis is the process of identifying opinions or emotions expressed in written text.

For example:

- "The movie was excellent and enjoyable" expresses positive sentiment.
- "The movie was disappointing and boring" expresses negative sentiment.

Sentiment analysis can be used in product reviews, customer feedback, social media monitoring, and movie-review platforms.

This project uses binary sentiment classification, meaning that every review is classified as either positive or negative.

## 2.4 Text Preprocessing

Text preprocessing is an important stage in NLP. It prepares raw text for further analysis.

Common preprocessing activities include:

- Converting text to lowercase.
- Removing HTML tags.
- Cleaning unnecessary symbols.
- Removing extra whitespace.
- Preparing text for feature extraction.

However, preprocessing must be performed carefully because some words are important for understanding sentiment.

For example, removing the word "not" from "not good" changes the meaning of the sentence.

Therefore, important negation words such as "not", "no", "nor", and "never" should be preserved.

## 2.5 TF-IDF

Term Frequency–Inverse Document Frequency (TF-IDF) is a technique used to convert text into numerical features.

Machine-learning algorithms require numerical input, so TF-IDF helps represent words according to their importance in a collection of documents.

TF-IDF considers two main factors:

1. Term Frequency: How frequently a word appears in a document.
2. Inverse Document Frequency: How common or uncommon the word is across the collection of documents.

This technique helps identify words that are useful for distinguishing between documents.

### Unigrams

Unigrams are individual words.

For example:

"The movie was excellent"

The unigrams are:

- The
- Movie
- Was
- Excellent

### Bigrams

Bigrams are combinations of two consecutive words.

For example:

"The movie was excellent"

Some bigrams are:

- The movie
- Movie was
- Was excellent

Bigrams can help represent expressions such as "not good", where the combination of words provides more information than one word alone.

## 2.6 Machine-Learning Algorithms

### 2.6.1 Majority-Class Baseline

The baseline always predicts the most common class in the training data. It shows the minimum performance a useful model should exceed.

### 2.6.2 Logistic Regression

Logistic Regression is a supervised machine-learning algorithm used for classification problems. It estimates the probability that an input belongs to a particular category. In this project it uses TF-IDF features to predict whether a movie review is positive or negative.

### 2.6.3 Ridge Classifier

The Ridge Classifier is a linear model that uses L2 regularization to limit large feature weights and reduce overfitting. It is well suited to high-dimensional text features.

## 2.7 Model Evaluation Metrics

The project uses several evaluation metrics.

**Accuracy:** Measures the proportion of all predictions that are correct.

**Precision:** Measures how many predictions for a particular class are actually correct.

**Recall:** Measures how many actual examples of a particular class are correctly identified.

**F1-score:** Combines precision and recall into one measure.

**Confusion Matrix:** Shows the number of correct and incorrect predictions for each class.

Using multiple evaluation metrics provides a more complete understanding of model performance than accuracy alone.

## 2.8 Summary

This chapter introduced the major concepts used in the project.

Natural Language Processing provides methods for analyzing written text, while TF-IDF converts text into numerical features.

Logistic Regression and Ridge Classifier are trained and compared with a majority-class baseline.

---

# CHAPTER THREE: RESEARCH METHODOLOGY

## 3.1 Introduction

This chapter explains the methodology followed to develop the movie-review sentiment-analysis system.

The project follows a supervised machine-learning approach. Labeled movie reviews are used to train algorithms to recognize positive and negative sentiment.

The main stages include dataset collection, data exploration, preprocessing, feature extraction, model training, and model evaluation.

## 3.2 Research Design

This project uses an experimental quantitative research design.

Different machine-learning algorithms are trained and evaluated using the same dataset and evaluation metrics.

Their performance is compared to identify the best-performing model for the selected classification task.

## 3.3 Dataset Description

The project uses the IMDB Dataset of 50K Movie Reviews, a CSV version of the Large Movie Review Dataset introduced by Maas et al. (2011).

Dataset source:

https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

Local location in the project:

`dataset/IMDB Dataset.csv`

| Dataset information | Number |
|---|---:|
| Total labeled reviews | 50,000 |
| Positive reviews | 25,000 |
| Negative reviews | 25,000 |

The file has two columns, `review` and `sentiment`. The processing script renames them to `text` and `label` and saves the cleaned data as `dataset/clean_movie_reviews.csv`.

## 3.4 Data Exploration

Data exploration is performed to understand the dataset before model training.

The following activities are conducted:

1. Check the total number of reviews.
2. Count positive and negative reviews.
3. Check for missing or empty reviews.
4. Identify duplicate reviews.
5. Examine review text.
6. Check class distribution.

These activities help identify potential data-quality problems.

## 3.5 Data Cleaning and Preprocessing

The script `src/data_processing.py` performs the following steps:

1. Removing rows with missing values.
2. Normalizing the labels.
3. Decoding HTML entities and removing HTML tags.
4. Removing extra whitespace and empty reviews.
5. Removing duplicate reviews before the train/test split.

The text is converted to lowercase during TF-IDF vectorization. Stopwords, including negation words, are kept in the main models.

## 3.6 Data Splitting

The cleaned labeled reviews are combined in one file and split into 70% training data (34,704 reviews) and 30% testing data (14,874 reviews). The original 25,000/25,000 partitions of the Large Movie Review Dataset are not used.

The split is stratified to preserve the class proportions, and the random seed is 42.

## 3.7 Feature Extraction

The review text is converted into numerical features using TF-IDF with `ngram_range=(1, 2)` (single words and two-word phrases) and `min_df=2`. The vectorizer is fitted only on the training data.

## 3.8 Model Training

| Experiment | Algorithm | Stopwords |
|---|---|---|
| 1 | Majority-class baseline | Not applicable |
| 2 | Logistic Regression (`max_iter=1000`) | Kept |
| 3 | Ridge Classifier (default settings) | Kept |
| 4 | Logistic Regression (`max_iter=1000`) | English stopwords removed |

All experiments use the same training and testing split.

## 3.9 Model Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

The classification report provides detailed performance for positive and negative sentiment.

The confusion matrix helps identify how many positive reviews were predicted as negative and how many negative reviews were predicted as positive.

Macro F1-score may be used as the main selection metric because it gives equal importance to both sentiment classes.

## 3.10 Error Analysis

Incorrectly classified test reviews are examined to find possible causes, such as sarcasm, negation and mixed opinions.

## 3.11 Prediction on New Reviews

The trained pipelines are saved with joblib in the `models/` folder. Five new reviews are used to demonstrate prediction, using Logistic Regression because it provides class probabilities.

## 3.12 Tools and Technologies

| Tool | Purpose |
|---|---|
| Python | Programming |
| pandas | Data preparation |
| NumPy | Numerical operations |
| scikit-learn | Machine learning and evaluation |
| joblib | Model saving and loading |
| Git and GitHub | Version control and project submission |

---

# CHAPTER FOUR: RESULTS AND DISCUSSION

## 4.1 Dataset Exploration Results

| Information | Result |
|---|---:|
| Total reviews loaded | 50,000 |
| Duplicate reviews removed | 422 |
| Empty reviews removed | 0 |
| Reviews after cleaning | 49,578 |
| Positive reviews | 24,882 |
| Negative reviews | 24,696 |
| Training reviews | 34,704 |
| Testing reviews | 14,874 |
| Median words per review | 172 |

## 4.2 Model Comparison Results

Precision, recall and F1-score are for the positive class.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Majority Baseline | 0.502 | 0.502 | 1.000 | 0.668 |
| Logistic Regression | 0.901 | 0.888 | 0.918 | 0.903 |
| Ridge Classifier | 0.915 | 0.904 | 0.930 | 0.917 |

Training accuracy was 0.953 for Logistic Regression and 0.998 for the Ridge Classifier.

## 4.3 Best Model Selection

**Best model:** Ridge Classifier with TF-IDF unigrams and bigrams.

It had the highest test accuracy (0.915) and F1-score (0.917). The larger gap between its training and test accuracy shows that it fits the training data more closely than Logistic Regression does.

## 4.4 Confusion Matrix

**Table: Confusion matrix of the Ridge Classifier**

| | Predicted negative | Predicted positive |
|---|---:|---:|
| Actual negative | 6,672 | 737 |
| Actual positive | 522 | 6,943 |

The model classified 13,615 reviews correctly and 1,259 incorrectly. It mislabeled negative reviews as positive more often than the reverse.

## 4.5 Error Analysis

Examples misclassified by the Ridge Classifier:

| Review | Actual | Predicted | Possible reason |
|---|---|---|---|
| Praise for a film version of Hamlet | Positive | Negative | Praise worded with "nothing" and "wasted" |
| An adult reassessing a teenage favourite horror film | Negative | Positive | Past praise mixed with present criticism |
| "This movie was by far the best ever..." | Negative | Positive | Sarcasm |
| A review comparing a film with the disliked Fargo | Positive | Negative | Criticism of another film |
| A reply to another reviewer's complaint | Positive | Negative | Negative wording that the writer goes on to reject |

## 4.6 New Review Predictions

| Movie Review | Predicted | Confidence |
|---|---|---:|
| This was one of the best movies I have ever watched. Excellent acting and story. | Positive | 94.64% |
| The movie was boring and terrible. I wasted my time watching it. | Negative | 98.59% |
| The film was interesting and the actors performed brilliantly. | Positive | 52.73% |
| I did not enjoy this movie. The story was weak and the acting was poor. | Negative | 93.71% |
| The movie was not bad, but it was not very impressive either. | Negative | 92.62% |

The predictions are reasonable, although the third has low confidence and the last review is mixed rather than clearly negative.

## 4.7 Discussion of Results

Both models performed far better than the baseline, and the Ridge Classifier performed best.

Removing English stopwords lowered Logistic Regression accuracy from 0.901 to 0.893 and F1-score from 0.903 to 0.896. With stopwords kept, "The movie was not good" was correctly predicted as negative; with stopwords removed it was predicted as positive. Keeping stopwords does not solve every case: both versions predicted "I did not enjoy this film" as positive.

Logistic Regression gave strong negative weights to words such as "bad", "worst" and "boring", and strong positive weights to "great", "excellent" and "best".

# CHAPTER FIVE: CONCLUSION AND RECOMMENDATIONS

## 5.1 Conclusion

This project developed a system that classifies movie reviews as positive or negative using TF-IDF features and machine learning.

**Final findings:** The Ridge Classifier achieved the best result, with 91.5% accuracy and an F1-score of 0.917. Logistic Regression achieved 90.1% and 0.903. Keeping stopwords gave slightly better results than removing them.

## 5.2 Recommendations

Based on the completed project, the following future improvements may be considered:

1. Test additional preprocessing techniques.
2. Experiment with different model parameters.
3. Compare traditional machine-learning methods with deep-learning approaches.
4. Test the model using reviews from other platforms.
5. Extend the classification task to include neutral sentiment.
6. Develop a simple web application that allows users to enter reviews and receive sentiment predictions.

These recommendations describe possible future work and should not be presented as completed project features.

## 5.3 Limitations

The project has several limitations:

1. It focuses only on positive and negative sentiment.
2. It uses English-language movie reviews.
3. TF-IDF does not fully understand the meaning and context of sentences.
4. Sarcasm and irony may be difficult to identify.
5. Mixed opinions within a single review may cause classification errors.
6. Model performance depends on the quality and characteristics of the dataset.
7. The models were compared on the test set, without a separate validation set or cross-validation.
8. Unigram-only features and other algorithms, such as Naive Bayes and Linear SVM, were not tested.

---

# REFERENCES

Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). *Learning Word Vectors for Sentiment Analysis*. Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies.

https://aclanthology.org/P11-1015/

Kaggle. *IMDB Dataset of 50K Movie Reviews*.

https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

Stanford AI Lab. *Large Movie Review Dataset*.

https://ai.stanford.edu/~amaas/data/sentiment/

Scikit-learn Developers. *Scikit-learn: Machine Learning in Python — User Guide*.

https://scikit-learn.org/stable/user_guide.html