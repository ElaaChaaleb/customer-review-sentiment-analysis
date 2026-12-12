# Customer Review Sentiment Analysis Using NLP & Machine Learning

## Project Overview

This project applies Natural Language Processing (NLP) and machine learning techniques to analyze customer reviews and classify them as positive or negative.

Using the Amazon Fine Food Reviews dataset, the project explores text preprocessing, feature extraction, sentiment classification, and visualization to extract meaningful insights from customer feedback.

Developed as an academic Data Mining project at Tunis Business School.

## Objectives

- Preprocess and clean textual customer reviews.
- Transform text into numerical features using TF-IDF.
- Classify reviews into positive and negative sentiments.
- Identify meaningful words and expressions through WordClouds.
- Train and compare two machine learning models.
- Evaluate model performance using classification metrics.

## Dataset

**Amazon Fine Food Reviews**

Source: [Kaggle Dataset](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews)

Sentiment labeling strategy:
- Scores 1–2: Negative
- Scores 4–5: Positive
- Score 3: Neutral (excluded)

The original dataset is not included in this repository. Please obtain it from the original source and place `REVIEWS.csv` in the project root before running the script.

## Methodology

### 1. Data Preprocessing
- Lowercasing
- Removing special characters
- Stopword removal
- Preserving negation words

### 2. Text Visualization
- Positive reviews WordCloud using TF-IDF weighting
- Negative reviews WordCloud using bigram analysis
- Sentiment distribution visualization

### 3. Feature Extraction
TF-IDF converts textual reviews into numerical representations for machine learning.

### 4. Machine Learning Models
- Multinomial Naive Bayes
- Logistic Regression

### 5. Model Evaluation
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrices

## Technologies

Python, Pandas, NumPy, NLTK, Scikit-learn, Matplotlib, Seaborn, WordCloud.

## Repository Structure

```text
Customer-Review-Sentiment-Analysis/
├── projectt.py
├── requirements.txt
├── README.md
├── .gitignore
└── visualizations/
    ├── sentiment_distribution.png
    ├── wordcloud_positive.png
    ├── wordcloud_negative.png
    ├── confusion_matrix_lr.png
    └── confusion_matrix_nb.png
```

## How to Run

1. Clone this repository.
2. Install the required packages:

```bash
pip install -r requirements.txt
```

3. Download the dataset from Kaggle and place `REVIEWS.csv` in the project root.
4. Run:

```bash
python projectt.py
```

Generated visualizations will be saved in the `visualizations/` folder.

## Academic Context

Tunis Business School  
Data Mining Project

## Author

**Elaa Chaaleb**  
Business Analytics Major | Information Technology Minor
