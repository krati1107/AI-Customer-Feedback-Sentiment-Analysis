# AI-Powered Customer Feedback Sentiment Analysis

## 🚀 Live Demo

[View Live Dashboard](https://ai-customer-feedback-sentiment-analysis.streamlit.app/)

## 💻 GitHub Repository

[View Source Code](https://github.com/krati1107/AI-Customer-Feedback-Sentiment-Analysis)

---

## 📌 Project Overview

Developed an AI-powered Customer Feedback Sentiment Analysis project using Python and Machine Learning to classify customer reviews into three categories: Positive, Negative, and Neutral.

The project helps analyse customer opinions, identify feedback patterns, and generate useful business insights through an interactive Streamlit dashboard.

## 🎯 Business Problem

Businesses receive large amounts of customer feedback, making manual review analysis time-consuming.

This project uses Natural Language Processing (NLP) and Machine Learning to automatically classify customer reviews and present sentiment trends through interactive visualizations.

## 🛠️ Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Natural Language Processing (NLP)
- TF-IDF Vectorization
- Logistic Regression
- Streamlit
- Plotly
- Matplotlib and Seaborn
- Excel and CSV

## 📊 Dataset Information

- Total original records: 45,647
- Original columns: 23
- Target variable: Sentiment
- Sentiment categories: Positive, Negative, Neutral

## ⚙️ Project Workflow

1. Loaded review data from Excel and CSV files.
2. Performed data cleaning and preprocessing.
3. Prepared review text and sentiment labels for machine learning.
4. Applied TF-IDF Vectorization to convert text into numerical features.
5. Trained a Logistic Regression classification model.
6. Evaluated the model using accuracy, precision, recall, F1-score, and a confusion matrix.
7. Saved the trained model using Joblib.
8. Integrated the trained model into an interactive Streamlit dashboard.

## 🤖 Machine Learning Model

- Algorithm: Logistic Regression
- Text Vectorization: TF-IDF
- Classification: Multiclass Classification
- Output Classes: Positive, Negative, Neutral

## 📈 Dashboard Features

- Upload customer feedback datasets in CSV and Excel formats.
- Automatically predict sentiment using the trained ML model.
- Display Positive, Negative, and Neutral review counts.
- Visualize sentiment distribution using charts.
- Analyse sentiment percentages.
- Compare predicted sentiment with existing sentiment labels.
- Perform category-wise sentiment analysis.
- Analyse customer ratings.
- Generate business insights.
- Filter reviews by sentiment.
- Download filtered review results as a CSV file.

## 📁 Project Structure

```text
AI-Customer-Feedback-Sentiment-Analysis/
│
├── dataset/
│   ├── data_dictionary.csv
│   ├── reviews_dataset.csv
│   ├── reviews_dataset.json
│   └── reviews_dataset.xlsx
│
├── src/
│   ├── load_data.py
│   ├── clean_data.py
│   ├── sentiment_analysis.py
│   ├── visualize.py
│   ├── train_model.py
│   ├── test_model.py
│   ├── check_duplicates.py
│   ├── check_sentiment_labels.py
│   ├── inspect_reviews.py
│   ├── prepare_ml_data.py
│   └── eda_analysis.py
│
├── outputs/
│   ├── cleaned_reviews.csv
│   ├── sentiment_results.csv
│   ├── ml_cleaned_reviews.csv
│   ├── sentiment_model.joblib
│   ├── confusion_matrix.csv
│   ├── sentiment_distribution.png
│   └── average_rating.png
│
├── app.py
├── requirements.txt
├── readme.md
└── .gitignore
```

## ▶️ How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/krati1107/AI-Customer-Feedback-Sentiment-Analysis.git
```

### 2. Navigate to the project folder

```bash
cd AI-Customer-Feedback-Sentiment-Analysis
```

### 3. Create and activate a virtual environment (Windows)

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit application

```bash
python -m streamlit run app.py
```

## 📉 Model Evaluation

The model was evaluated using a grouped train-test split to prevent identical normalized review texts from appearing in both training and testing sets.

- Model accuracy: Approximately 99.92% on the prepared dataset.

This is a preliminary result. Further validation using independent, real-world customer reviews is required to assess how well the model generalizes to unseen feedback.

## 🔮 Future Improvements

- Improve model generalization using diverse real-world customer reviews.
- Explore advanced NLP techniques.
- Implement aspect-based sentiment analysis.
- Improve dashboard reporting and visualizations.

## 👩‍💻 Author

**Krati Srivastava**

Aspiring Data Analyst | Python | SQL | Power BI | Excel

[GitHub](https://github.com/krati1107) | [LinkedIn](https://linkedin.com/in/krati-shrivastava-analyst)
