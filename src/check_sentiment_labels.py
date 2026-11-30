
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "dataset", "reviews_dataset.xlsx"
)

df = pd.read_excel(DATA_PATH)

df = df[["review", "sentiment"]].dropna()

df["review"] = df["review"].astype(str)
df["sentiment"] = df["sentiment"].astype(str).str.title()

# Search for mixed sentiment wording
positive_words = [
    "excellent", "great", "happy", "love", "satisfied",
    "wonderful", "amazing", "perfect"
]

negative_words = [
    "disappointing", "disappointed", "terrible",
    "poor", "waste of money", "regret", "bad"
]

def check_mixed_sentiment(review):
    text = review.lower()

    has_positive = any(word in text for word in positive_words)
    has_negative = any(word in text for word in negative_words)

    return has_positive and has_negative

df["mixed_wording"] = df["review"].apply(check_mixed_sentiment)

mixed_reviews = df[df["mixed_wording"]]

print("Total reviews:", len(df))
print("Reviews with mixed sentiment wording:", len(mixed_reviews))

print("\nExamples:")
for _, row in mixed_reviews.head(15).iterrows():
    print("\nLabel:", row["sentiment"])
    print("Review:", row["review"])

# Save results
output_path = os.path.join(
    BASE_DIR, "outputs", "mixed_sentiment_reviews.csv"
)

mixed_reviews.to_csv(output_path, index=False)

print("\nResults saved:", output_path)
