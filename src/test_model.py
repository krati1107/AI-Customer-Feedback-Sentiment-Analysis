
import os
import joblib

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR, "outputs", "sentiment_model.joblib"
)

# Load trained ML model
print("Loading trained ML model...")

model = joblib.load(MODEL_PATH)

# New sample reviews
sample_reviews = [
    "The product is amazing and the quality is excellent.",
    "Very poor quality. I am completely disappointed.",
    "The product is average and works as expected.",
    "I love this product but the delivery was very slow."
]

# Predict sentiment
predictions = model.predict(sample_reviews)

# Display predictions
print("\nML Model Sentiment Predictions:\n")

for review, sentiment in zip(sample_reviews, predictions):
    print("Review:", review)
    print("Predicted Sentiment:", sentiment)
    print("-" * 60)
