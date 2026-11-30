
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

print("Creating Sentiment Visualizations...")

# Project directory
project_path = Path(__file__).resolve().parents[1]

# Load sentiment results
file_path = project_path / "outputs" / "sentiment_results.csv"
df = pd.read_csv(file_path)

# Create output folder
output_folder = project_path / "outputs"
output_folder.mkdir(exist_ok=True)

# Sentiment distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="predicted_sentiment")
plt.title("Customer Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.tight_layout()
plt.savefig(output_folder / "sentiment_distribution.png")
plt.close()

# Average rating by sentiment
plt.figure(figsize=(8, 5))
sns.barplot(data=df, x="predicted_sentiment", y="rating")
plt.title("Average Rating by Predicted Sentiment")
plt.xlabel("Sentiment")
plt.ylabel("Average Rating")
plt.tight_layout()
plt.savefig(output_folder / "average_rating.png")
plt.close()

print("Visualizations created successfully!")
print("Saved in:", output_folder)
