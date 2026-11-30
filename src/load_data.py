
import pandas as pd
from pathlib import Path

# Get project folder path
project_path = Path(__file__).resolve().parents[1]

# Excel dataset path
file_path = project_path / "dataset" / "reviews_dataset.xlsx"

# Load Excel dataset
df = pd.read_excel(file_path)

# Display dataset information
print("Dataset Loaded Successfully!")

print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())


import pandas as pd
from pathlib import Path

print("Starting Customer Feedback Analysis...")

# Project directory
project_path = Path(__file__).resolve().parents[1]

# Dataset location
file_path = project_path / "dataset" / "reviews_dataset.xlsx"

# Check if dataset exists
if not file_path.exists():
    print("Dataset not found!")
else:
    # Load Excel file
    df = pd.read_excel(file_path)

    print("\nDataset Loaded Successfully!")

    print("\nDataset Shape:")
    print(df.shape)

    print("\nFirst 5 Records:")
    print(df.head())

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Records:")
    print(df.duplicated().sum())

