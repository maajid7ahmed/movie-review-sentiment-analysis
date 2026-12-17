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

The project uses the IMDb Large Movie Review Dataset, which contains 50,000 labeled reviews divided into positive and negative categories. Text preprocessing and Term Frequency–Inverse Document Frequency (TF-IDF) are used to prepare the reviews for machine learning.

Three machine-learning algorithms are compared: Multinomial Naive Bayes, Logistic Regression, and Linear Support Vector Machine (SVM). Their performance is evaluated using accuracy, precision, recall, F1-score, and confusion matrices.

The results will identify the best-performing model based on the experiments conducted.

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
4. To train three machine-learning classification algorithms.
5. To compare the performance of the selected algorithms.
6. To evaluate the models using appropriate classification metrics.
7. To identify and analyze incorrectly classified reviews.
8. To develop a system that predicts sentiment from new movie reviews.

## 1.5 Research Questions

1. How can Natural Language Processing be used to classify movie reviews?
2. How do different machine-learning algorithms perform in movie-review sentiment classification?
3. Does using bigram features improve classification performance compared with unigram features?
4. What types of movie reviews are difficult for the trained model to classify correctly?

## 1.6 Scope of the Study

This project focuses on sentiment analysis of English-language movie reviews.

The system classifies reviews into two categories:

- Positive
- Negative

The project uses the IMDb Large Movie Review Dataset and compares three traditional machine-learning algorithms.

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

### 2.6.1 Multinomial Naive Bayes

Multinomial Naive Bayes is a supervised machine-learning algorithm based on probability.

It is commonly used for text classification because it can efficiently classify documents using their word features.

The algorithm calculates the probability that a review belongs to a particular sentiment category.

It is included in this project as one of the classification models.

### 2.6.2 Logistic Regression

Logistic Regression is a supervised machine-learning algorithm used for classification problems.

It estimates the probability that an input belongs to a particular category.

In this project, Logistic Regression uses TF-IDF features to predict whether a movie review is positive or negative.

### 2.6.3 Linear Support Vector Machine

Support Vector Machine is a machine-learning algorithm used for classification.

Linear SVM attempts to identify a decision boundary that separates different classes.

It is commonly applied to text-classification problems because it can work with high-dimensional numerical text features.

This project uses Linear SVM to classify positive and negative movie reviews.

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

Multinomial Naive Bayes, Logistic Regression, and Linear SVM are used to train and compare sentiment-classification models.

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

The project uses the IMDb Large Movie Review Dataset introduced by Maas et al. (2011).

Dataset source:

https://ai.stanford.edu/~amaas/data/sentiment/

The dataset contains:

| Dataset information | Number |
|---|---:|
| Total labeled reviews | 50,000 |
| Positive reviews | 25,000 |
| Negative reviews | 25,000 |
| Original training reviews | 25,000 |
| Original testing reviews | 25,000 |

The dataset contains separate folders for positive and negative reviews.

Each review is stored in a text file.

The project loads these files and assigns the appropriate sentiment label.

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

The review text is cleaned before feature extraction.

The preprocessing process includes:

1. Converting text to lowercase where appropriate.
2. Removing HTML tags.
3. Removing unnecessary formatting.
4. Removing extra whitespace.
5. Preserving meaningful sentiment expressions.

Negation words must be preserved because they can change the meaning of a sentence.

Duplicate reviews should be removed before the final training and testing split to reduce the risk of the same review appearing in both sets.

## 3.6 Data Splitting

The dataset is divided into training and testing data.

The training data is used to teach the machine-learning algorithms.

The testing data is used to evaluate their performance on reviews not used for training.

A stratified split is used to preserve the proportion of positive and negative reviews in both sets.

The random seed is documented so that the experiment can be reproduced.

**Implementation note:** The final code must document whether the original IMDb training and testing partitions are preserved or whether the labeled reviews are combined and split again. If creating a new split, remove duplicates first and use a stratified split. Do not place the same review in both partitions.

## 3.7 Feature Extraction

After preprocessing, the review text is converted into numerical features using TF-IDF.

Two configurations are tested:

- Unigrams: `ngram_range=(1, 1)`
- Unigrams and bigrams: `ngram_range=(1, 2)`

The TF-IDF vectorizer is fitted only on the training data and then used to transform the testing data.

This prevents information from the testing dataset from influencing the training process.

## 3.8 Model Training

Three machine-learning algorithms are trained:

1. Multinomial Naive Bayes.
2. Logistic Regression.
3. Linear Support Vector Machine.

Each algorithm is tested with both TF-IDF configurations.

This produces six experiments.

| Experiment | Algorithm | Features |
|---|---|---|
| 1 | Naive Bayes | Unigrams |
| 2 | Naive Bayes | Unigrams + Bigrams |
| 3 | Logistic Regression | Unigrams |
| 4 | Logistic Regression | Unigrams + Bigrams |
| 5 | Linear SVM | Unigrams |
| 6 | Linear SVM | Unigrams + Bigrams |

All experiments use the same training and testing split for a fair comparison.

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

After selecting the best-performing model, incorrectly classified reviews are examined.

At least five incorrect predictions will be analyzed where available.

The analysis considers:

- The original review.
- The actual sentiment.
- The predicted sentiment.
- Possible reasons for the incorrect prediction.

Possible reasons include sarcasm, negation, mixed opinions, and ambiguous language.

## 3.11 Prediction on New Reviews

The final trained model is saved using joblib.

It is then tested using new movie reviews that were not included in the training or testing data.

At least three new examples are used to demonstrate how the system predicts positive or negative sentiment.

## 3.12 Tools and Technologies

| Tool | Purpose |
|---|---|
| Python | Programming |
| pandas | Data preparation |
| NumPy | Numerical operations |
| scikit-learn | Machine learning and evaluation |
| Matplotlib | Charts |
| Seaborn | Confusion matrix visualization |
| joblib | Model saving and loading |
| Git and GitHub | Version control and project submission |

---

# CHAPTER FOUR: RESULTS AND DISCUSSION

**Important:** Complete this chapter after running your actual experiments. Do not invent model scores or results.

## 4.1 Dataset Exploration Results

Report the actual dataset exploration results.

| Information | Result |
|---|---|
| Total reviews loaded | To be completed |
| Positive reviews | To be completed |
| Negative reviews | To be completed |
| Duplicate reviews removed | To be completed |
| Empty reviews removed | To be completed |
| Training reviews | To be completed |
| Testing reviews | To be completed |

## 4.2 Model Comparison Results

The following table will be completed after training all six experiments.

| Model | Features | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|---|
| Naive Bayes | Unigrams | Pending | Pending | Pending | Pending |
| Naive Bayes | Unigrams + Bigrams | Pending | Pending | Pending | Pending |
| Logistic Regression | Unigrams | Pending | Pending | Pending | Pending |
| Logistic Regression | Unigrams + Bigrams | Pending | Pending | Pending | Pending |
| Linear SVM | Unigrams | Pending | Pending | Pending | Pending |
| Linear SVM | Unigrams + Bigrams | Pending | Pending | Pending | Pending |

State whether precision, recall, and F1-score are macro averages, weighted averages, or class-specific measurements.

## 4.3 Best Model Selection

**Best model:** To be completed.

**Best TF-IDF configuration:** To be completed.

**Selection metric:** To be completed.

**Accuracy:** To be completed.

**Precision:** To be completed.

**Recall:** To be completed.

**F1-score:** To be completed.

The best model will be selected based on the measured evaluation results.

The discussion should explain why the selected model performed better or worse than the other algorithms.

## 4.4 Confusion Matrix

Insert the confusion matrix produced by the evaluation script.

**Figure 1: Confusion Matrix of the Best Model**

[Insert confusion_matrix.png here.]

Explain the number of correctly and incorrectly classified positive and negative reviews.

## 4.5 Error Analysis

At least five incorrectly classified reviews should be examined.

| Example | Actual sentiment | Predicted sentiment | Possible reason |
|---|---|---|---|
| 1 | To be completed | To be completed | To be completed |
| 2 | To be completed | To be completed | To be completed |
| 3 | To be completed | To be completed | To be completed |
| 4 | To be completed | To be completed | To be completed |
| 5 | To be completed | To be completed | To be completed |

Discuss patterns supported by the actual examples.

## 4.6 New Review Predictions

Test the selected model using at least three new movie reviews.

| Movie Review | Predicted Sentiment |
|---|---|
| Insert new review 1 | To be completed |
| Insert new review 2 | To be completed |
| Insert new review 3 | To be completed |

Explain whether the predictions appear reasonable.

## 4.7 Discussion of Results

Discuss the following questions using your actual experimental findings:

1. Which machine-learning algorithm achieved the best performance?
2. Did bigrams improve performance compared with unigrams?
3. Which algorithm performed worst?
4. What types of reviews were difficult to classify?
5. What limitations were observed during the experiments?

The discussion must be based on the results generated by the project.

---

# CHAPTER FIVE: CONCLUSION AND RECOMMENDATIONS

## 5.1 Conclusion

This project focuses on developing a movie-review sentiment-analysis system using Natural Language Processing and machine learning.

The project uses the IMDb Large Movie Review Dataset to train models that classify movie reviews into positive and negative categories.

TF-IDF is used to convert review text into numerical features. Three machine-learning algorithms are compared: Multinomial Naive Bayes, Logistic Regression, and Linear Support Vector Machine.

The models are evaluated using accuracy, precision, recall, F1-score, and confusion matrices.

The final conclusion will be based on the actual experimental results and will identify the best-performing algorithm and feature configuration.

**Final findings:** Complete this section after the experiments have been conducted.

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

---

# REFERENCES

Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). *Learning Word Vectors for Sentiment Analysis*. Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies.

https://aclanthology.org/P11-1015/

Stanford AI Lab. *Large Movie Review Dataset*.

https://ai.stanford.edu/~amaas/data/sentiment/

Scikit-learn Developers. *Scikit-learn: Machine Learning in Python — User Guide*.

https://scikit-learn.org/stable/user_guide.html