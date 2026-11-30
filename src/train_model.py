
import os
import re
import joblib
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "outputs", "ml_cleaned_reviews.csv"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load cleaned dataset
print("Loading cleaned dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)

# Prepare data
df = df[["review", "sentiment"]].copy()

df["review"] = df["review"].fillna("").astype(str).str.strip()
df["sentiment"] = (
    df["sentiment"].fillna("").astype(str).str.strip().str.title()
)

valid_labels = ["Positive", "Negative", "Neutral"]

df = df[
    (df["review"] != "") &
    (df["sentiment"].isin(valid_labels))
].copy()

print("\nCleaned dataset shape:", df.shape)

print("\nSentiment distribution:")
print(df["sentiment"].value_counts())

# Normalize reviews for grouping
def normalize_review(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["normalized_review"] = df["review"].apply(normalize_review)

# Remove empty normalized reviews
df = df[df["normalized_review"] != ""].copy()

# Features, target and groups
X = df["review"]
y = df["sentiment"]
groups = df["normalized_review"]

# Split data by unique review groups
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

overlap = len(
    set(groups.iloc[train_idx]) &
    set(groups.iloc[test_idx])
)

print("Overlapping review groups:", overlap)

# Build ML pipeline
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            stop_words="english"
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        )
    )
])

# Train model
print("\nTraining Machine Learning model...")

model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=valid_labels,
        zero_division=0
    )
)

# Confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=valid_labels
)

cm_df = pd.DataFrame(
    cm,
    index=valid_labels,
    columns=valid_labels
)

cm_df.to_csv(
    os.path.join(OUTPUT_DIR, "confusion_matrix.csv")
)

# Save trained model
model_path = os.path.join(
    OUTPUT_DIR, "sentiment_model.joblib"
)

joblib.dump(model, model_path)

print("\nModel trained and saved successfully!")
print("Model location:", model_path)


