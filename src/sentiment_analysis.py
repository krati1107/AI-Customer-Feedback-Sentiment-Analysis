
import pandas as pd
from textblob import TextBlob
from pathlib import Path

print("Starting Sentiment Analysis...")

# Project directory
project_path = Path(__file__).resolve().parents[1]

# Load cleaned dataset
file_path = project_path / "outputs" / "cleaned_reviews.csv"
df = pd.read_csv(file_path)

# Function to identify sentiment
def analyze_sentiment(text):
    polarity = TextBlob(str(text)).sentiment.polarity

    if polarity > 0:
        return "Positive"
    elif polarity < 0:
        return "Negative"
    else:
        return "Neutral"

# Apply sentiment analysis
df["predicted_sentiment"] = df["cleaned_review"].apply(analyze_sentiment)

# Save results
output_path = project_path / "outputs" / "sentiment_results.csv"
df.to_csv(output_path, index=False)

# Display results
print("\nSentiment Analysis Completed!")
print("\nPredicted Sentiment Distribution:")
print(df["predicted_sentiment"].value_counts())

print("\nSample Results:")
print(df[["review", "predicted_sentiment"]].head(10))

print("\nResults saved at:", output_path)

