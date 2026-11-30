
import os
import re
import pandas as pd

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "dataset", "reviews_dataset.xlsx"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load dataset
print("Loading dataset...")
df = pd.read_excel(DATA_PATH)

# Keep required columns
df = df[["review", "sentiment"]].copy()

df = df.dropna(subset=["review", "sentiment"])

df["review"] = df["review"].astype(str).str.strip()
df["sentiment"] = df["sentiment"].astype(str).str.strip().str.title()

# Normalize review text
def normalize_review(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["normalized_review"] = df["review"].apply(normalize_review)

# Remove empty reviews
df = df[df["normalized_review"] != ""]

# Check duplicate reviews
total_reviews = len(df)
unique_reviews = df["normalized_review"].nunique()

duplicate_groups = df[
    df.duplicated("normalized_review", keep=False)
]

# Check reviews with conflicting sentiment labels
label_counts = df.groupby("normalized_review")["sentiment"].nunique()

conflicting_reviews = label_counts[label_counts > 1]

print("\n----- DUPLICATE REVIEW AUDIT -----")
print("Total reviews:", total_reviews)
print("Unique review texts:", unique_reviews)
print("Repeated review groups:", len(duplicate_groups["normalized_review"].unique()))
print("Rows belonging to repeated groups:", len(duplicate_groups))
print("Reviews with conflicting sentiment labels:", len(conflicting_reviews))

# Save repeated reviews for inspection
if not duplicate_groups.empty:
    duplicate_groups.to_csv(
        os.path.join(OUTPUT_DIR, "duplicate_reviews.csv"),
        index=False
    )
    print("\nDuplicate reviews saved in outputs/duplicate_reviews.csv")

if len(conflicting_reviews) > 0:
    print("\nExamples of reviews with conflicting labels:")
    print(conflicting_reviews.head(5))

print("\nAudit completed!")
