# AI-Powered Customer Feedback Sentiment Analysis

## Project Overview

Developed an AI-powered customer feedback analysis project to analyse customer reviews and identify Positive, Negative, and Neutral sentiments using Machine Learning.

The project helps understand customer opinions, monitor feedback patterns, and generate useful business insights through an interactive Streamlit dashboard.

## Business Problem

Businesses receive large amounts of customer feedback. Manually analysing every review takes time.

This project uses Natural Language Processing (NLP) and Machine Learning to automatically classify customer reviews and present sentiment trends through visualizations.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- Streamlit
- Plotly
- Matplotlib
- Seaborn
- Excel / CSV

## Dataset Information

- Total original records: 45,647
- Original columns: 23
- Target variable: Sentiment
- Sentiment categories: Positive, Negative, Neutral

## Project Workflow

1. Loaded customer review data from Excel and CSV files.
2. Performed data cleaning and preprocessing.
3. Prepared review text and sentiment labels for Machine Learning.
4. Applied TF-IDF Vectorization to convert text into numerical features.
5. Trained a Logistic Regression classification model.
6. Evaluated the model using accuracy, precision, recall, F1-score, and a confusion matrix.
7. Saved the trained model using Joblib.
8. Integrated the model into an interactive Streamlit dashboard.

## Machine Learning Model

- Algorithm: Logistic Regression
- Text Vectorization: TF-IDF
- Classification: Multiclass classification
- Output: Positive, Negative, Neutral

## Dashboard Features

- Upload CSV and Excel datasets
- Automatic sentiment prediction
- Positive, Negative, and Neutral review counts
- Sentiment distribution pie chart
- Sentiment percentage analysis
- Comparison with existing sentiment labels
- Category-wise sentiment analysis
- Customer rating analysis
- Business insights
- Filter reviews by sentiment
- Download filtered review results

## Project Structure

```text
AI-Customer-Feedback-Sentiment-Analysis/
│
├── dataset/
│   └── reviews_dataset.xlsx
│
├── src/
│   ├── load_data.py
│   ├── clean_data.py
│   ├── sentiment_analysis.py
│   ├── visualize.py
│   ├── train_model.py
│   ├── test_model.py
│   └── prepare_ml_data.py
│
├── outputs/
│   ├── cleaned_reviews.csv
│   ├── sentiment_results.csv
│   ├── ml_cleaned_reviews.csv
│   └── sentiment_model.joblib
│
├── app.py
├── requirements.txt
└── README.md
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_LINK
```

### 2. Navigate to the project folder

```bash
cd AI-Customer-Feedback-Sentiment-Analysis
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
python -m streamlit run app.py
```

## Model Evaluation

The model was evaluated using a grouped train-test split to prevent identical normalized review texts from appearing in both sets.

The current test result is approximately 99.92% accuracy on the prepared dataset. This is a preliminary result and requires further validation on independent, real-world customer reviews.

## Future Improvements

- Improve model generalization using real-world customer reviews.
- Explore advanced NLP techniques.
- Add aspect-based sentiment analysis.
- Improve dashboard reporting and visualizations.

## Author

Krati Srivastava

Aspiring Data Analyst | Python | SQL | Power BI | Excel
