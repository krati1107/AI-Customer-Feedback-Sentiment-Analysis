
import pandas as pd
from pathlib import Path

print("Starting Data Cleaning...")

# Project directory
project_path = Path(__file__).resolve().parents[1]

# Load dataset
file_path = project_path / "dataset" / "reviews_dataset.xlsx"
df = pd.read_excel(file_path)

print("Original Dataset Shape:", df.shape)

# Remove duplicate records
df = df.drop_duplicates()

# Remove rows with empty review text
df = df.dropna(subset=["review"])

# Clean review text
df["review"] = df["review"].astype(str).str.strip()

# Remove empty reviews
df = df[df["review"] != ""]

# Convert review text to lowercase
df["cleaned_review"] = df["review"].str.lower()

# Save cleaned dataset
output_path = project_path / "outputs" / "cleaned_reviews.csv"
df.to_csv(output_path, index=False)

print("Data Cleaning Completed!")
print("Cleaned Dataset Shape:", df.shape)
print("Cleaned file saved at:", output_path)
