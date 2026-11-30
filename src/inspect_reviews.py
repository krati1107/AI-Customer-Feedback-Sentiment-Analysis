
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "dataset", "reviews_dataset.xlsx"
)

df = pd.read_excel(DATA_PATH)

df = df[["review", "sentiment"]].dropna()

print("Random review examples by sentiment:\n")

for sentiment in ["Positive", "Negative", "Neutral"]:
    print("\n", "=" * 50)
    print("SENTIMENT:", sentiment)
    print("=" * 50)

    samples = df[df["sentiment"].str.title() == sentiment].sample(
        n=5,
        random_state=42
    )

    for index, row in samples.iterrows():
        print("-", row["review"])
