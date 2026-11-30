
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
project_path = Path(__file__).resolve().parents[1]

input_path = project_path / "outputs" / "cleaned_reviews.csv"
output_path = project_path / "outputs"

# Load cleaned data
df = pd.read_csv(input_path)

print("EDA Analysis Started")
print("Dataset Shape:", df.shape)

# 1. Sentiment Distribution
print("\n1. Sentiment Distribution")

sentiment_count = df["sentiment"].value_counts()
print(sentiment_count)

sentiment_count.to_csv(
    output_path / "sentiment_distribution.csv"
)

# 2. Average Customer Rating
print("\n2. Average Customer Rating")

print("Average Rating:", df["rating"].mean())

print("\nRating Distribution:")
print(df["rating"].value_counts().sort_index())

# 3. Top Product Categories
print("\n3. Top Product Categories")

category_count = df["category"].value_counts().head(10)
print(category_count)

category_count.to_csv(
    output_path / "category_analysis.csv"
)

# 4. Monthly Review Trends
print("\n4. Monthly Review Trends")

df["review_date"] = pd.to_datetime(
    df["review_date"], errors="coerce"
)

df["month"] = df["review_date"].dt.to_period("M").astype(str)

monthly_reviews = df.groupby("month").size()

print(monthly_reviews.head(10))

monthly_reviews.to_csv(
    output_path / "monthly_trends.csv"
)

# 5. Sentiment Visualization
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="sentiment")

plt.title("Customer Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.tight_layout()

plt.savefig(output_path / "sentiment_chart.png")
plt.show()

# 6. Rating Visualization
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="rating")

plt.title("Customer Rating Distribution")
plt.xlabel("Rating")
plt.ylabel("Number of Reviews")
plt.tight_layout()

plt.savefig(output_path / "rating_chart.png")
plt.show()

# 7. Category Visualization
plt.figure(figsize=(10, 6))
category_count.sort_values().plot(kind="barh")

plt.title("Top 10 Reviewed Categories")
plt.xlabel("Number of Reviews")
plt.ylabel("Category")
plt.tight_layout()

plt.savefig(output_path / "category_chart.png")
plt.show()

print("\nEDA Analysis Completed Successfully!")

