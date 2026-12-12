
# ============================================================
# CUSTOMER REVIEW SENTIMENT ANALYSIS
# NLP & MACHINE LEARNING
# Tunis Business School
# ============================================================

# =========================
# 1. IMPORT LIBRARIES
# =========================
from pathlib import Path
import re

import pandas as pd
import nltk
import matplotlib.pyplot as plt
import seaborn as sns

from wordcloud import WordCloud
from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =========================
# 2. PROJECT PATHS & SETTINGS
# =========================
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "visualizations"
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42

# =========================
# 3. LOAD DATA
# =========================
DATA_PATH = BASE_DIR / "REVIEWS.csv"

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

# =========================
# 4. DATA PREPARATION
# =========================
df = df.dropna(subset=["Summary", "Score"]).copy()

def get_sentiment(score):
    if score <= 2:
        return "negative"
    elif score >= 4:
        return "positive"
    return "neutral"

df["Sentiment"] = df["Score"].apply(get_sentiment)

# Remove neutral reviews
df = df[df["Sentiment"] != "neutral"].copy()

df = df[["Summary", "Sentiment"]]

print("\nSentiment distribution:")
print(df["Sentiment"].value_counts())

# =========================
# 5. TEXT CLEANING
# =========================
nltk.download("stopwords", quiet=True)

stop_words = set(stopwords.words("english"))

# Preserve negation words
negation_words = {"not", "no", "never", "n't"}
stop_words = stop_words - negation_words

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z]", " ", text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

df["Cleaned"] = df["Summary"].apply(clean_text)

# Remove empty cleaned reviews
df = df[df["Cleaned"].str.strip() != ""].copy()

# =========================
# 6. POSITIVE REVIEWS WORDCLOUD
# =========================
positive_df = df[df["Sentiment"] == "positive"]

tfidf_pos = TfidfVectorizer(max_features=100)
X_pos = tfidf_pos.fit_transform(positive_df["Cleaned"])

words_pos = tfidf_pos.get_feature_names_out()
scores_pos = X_pos.sum(axis=0).A1

freq_pos = dict(zip(words_pos, scores_pos))

wc_pos = WordCloud(
    width=1000,
    height=500,
    background_color="white",
    colormap="Greens"
).generate_from_frequencies(freq_pos)

plt.figure(figsize=(12, 6))
plt.imshow(wc_pos)
plt.axis("off")
plt.title("Positive Reviews WordCloud")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "wordcloud_positive.png", dpi=300)
plt.show()
plt.close()

# =========================
# 7. NEGATIVE REVIEWS WORDCLOUD
#    BIGRAM ANALYSIS
# =========================
negative_df = df[df["Sentiment"] == "negative"].copy()

bad_words = {"good", "great", "nice", "love", "excellent"}

def remove_bad_words(text):
    return " ".join(
        word for word in text.split()
        if word not in bad_words
    )

negative_df["Cleaned2"] = negative_df["Cleaned"].apply(remove_bad_words)

vectorizer_bigram = CountVectorizer(
    ngram_range=(2, 2),
    max_features=100
)

X_neg = vectorizer_bigram.fit_transform(negative_df["Cleaned2"])

bigrams = vectorizer_bigram.get_feature_names_out()
counts = X_neg.sum(axis=0).A1

freq_neg = dict(zip(bigrams, counts))

wc_neg = WordCloud(
    width=1000,
    height=500,
    background_color="white",
    colormap="Reds"
).generate_from_frequencies(freq_neg)

plt.figure(figsize=(12, 6))
plt.imshow(wc_neg)
plt.axis("off")
plt.title("Negative Reviews WordCloud (Bigrams)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "wordcloud_negative.png", dpi=300)
plt.show()
plt.close()

# =========================
# 8. SENTIMENT DISTRIBUTION
# =========================
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Sentiment",
    order=["negative", "positive"]
)

plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "sentiment_distribution.png", dpi=300)
plt.show()
plt.close()

# =========================
# 9. TRAIN / TEST SPLIT
# =========================
X_text = df["Cleaned"]
y = df["Sentiment"]

X_train_text, X_test_text, y_train, y_test = train_test_split(
    X_text,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)

# =========================
# 10. TF-IDF FEATURE EXTRACTION
# =========================
vectorizer = TfidfVectorizer(max_features=5000)

# Fit only on training data to prevent data leakage
X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

# =========================
# 11. NAIVE BAYES
# =========================
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)

y_pred_nb = nb_model.predict(X_test)

print("\n========== NAIVE BAYES ==========")
print("Accuracy:", accuracy_score(y_test, y_pred_nb))
print(classification_report(y_test, y_pred_nb))

# =========================
# 12. LOGISTIC REGRESSION
# =========================
lr_model = LogisticRegression(
    max_iter=1000,
    random_state=RANDOM_STATE
)

lr_model.fit(X_train, y_train)

y_pred_lr = lr_model.predict(X_test)

print("\n====== LOGISTIC REGRESSION ======")
print("Accuracy:", accuracy_score(y_test, y_pred_lr))
print(classification_report(y_test, y_pred_lr))

# =========================
# 13. CONFUSION MATRICES
# =========================
class_labels = ["negative", "positive"]

# Logistic Regression
cm_lr = confusion_matrix(
    y_test,
    y_pred_lr,
    labels=class_labels
)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm_lr,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_labels,
    yticklabels=class_labels
)

plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix_lr.png", dpi=300)
plt.show()
plt.close()

# Naive Bayes
cm_nb = confusion_matrix(
    y_test,
    y_pred_nb,
    labels=class_labels
)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm_nb,
    annot=True,
    fmt="d",
    cmap="Reds",
    xticklabels=class_labels,
    yticklabels=class_labels
)

plt.title("Confusion Matrix - Naive Bayes")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix_nb.png", dpi=300)
plt.show()
plt.close()

# =========================
# 14. SAMPLE PREDICTIONS
# =========================
print("\n========== SAMPLE PREDICTIONS ==========")

sample_size = min(5, len(X_test_text))

for i in range(sample_size):
    review = X_test_text.iloc[i]

    prediction = nb_model.predict(
        vectorizer.transform([review])
    )[0]

    print("\nReview:", review)
    print("Actual sentiment:", y_test.iloc[i])
    print("Predicted sentiment:", prediction)

print("\nAll visualizations saved in:", OUTPUT_DIR)
print("\nProject execution completed successfully!")
