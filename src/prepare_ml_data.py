
import os
import re
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "dataset", "reviews_dataset.xlsx"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR, "outputs", "ml_cleaned_reviews.csv"
)

# Load original dataset
df = pd.read_excel(DATA_PATH)

df = df[["review", "sentiment"]].copy()

df = df.dropna(subset=["review", "sentiment"])

df["review"] = df["review"].astype(str).str.strip()
df["sentiment"] = df["sentiment"].astype(str).str.strip().str.title()

valid_labels = ["Positive", "Negative", "Neutral"]

df = df[
    (df["review"] != "") &
    (df["sentiment"].isin(valid_labels))
].copy()

# Identify mixed sentiment wording
positive_words = [
    "excellent", "great", "happy", "love",
    "satisfied", "wonderful", "amazing", "perfect"
]

negative_words = [
    "disappointing", "disappointed", "terrible",
    "poor", "waste of money", "regret", "bad"
]

def has_mixed_sentiment(review):
    text = review.lower()

    has_positive = any(word in text for word in positive_words)
    has_negative = any(word in text for word in negative_words)

    return has_positive and has_negative

df["mixed_wording"] = df["review"].apply(has_mixed_sentiment)

# Remove mixed-wording reviews
clean_df = df[~df["mixed_wording"]].copy()

clean_df = clean_df[["review", "sentiment"]]

# Save separate ML dataset
clean_df.to_csv(OUTPUT_PATH, index=False)

print("Original valid records:", len(df))
print("Mixed-wording records removed:", len(df) - len(clean_df))
print("Cleaned ML records:", len(clean_df))

print("\nCleaned sentiment distribution:")
print(clean_df["sentiment"].value_counts())

print("\nCleaned dataset saved at:")
print(OUTPUT_PATH)
