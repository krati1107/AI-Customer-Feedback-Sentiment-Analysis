
import os
import joblib
import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.metrics import accuracy_score, classification_report


# Page configuration
st.set_page_config(
    page_title="Customer Feedback Analysis",
    page_icon="📊",
    layout="wide"
)


# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(
    BASE_DIR, "outputs", "sentiment_model.joblib"
)


# Load trained ML model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# Dashboard title
st.title("📊 AI-Powered Customer Feedback Analysis")
st.write(
    "Analyse customer reviews and understand customer sentiment "
    "using Machine Learning."
)


# Check and load model
try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load the trained model: {e}")
    st.stop()


# File uploader
uploaded_file = st.file_uploader(
    "Upload your customer feedback dataset",
    type=["csv", "xlsx"]
)


if uploaded_file is not None:

    # Read dataset
    try:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

    except Exception as e:
        st.error(f"Unable to read the dataset: {e}")
        st.stop()

    st.success("Dataset uploaded successfully!")

    if "review" not in df.columns:
        st.error("Dataset must contain a 'review' column.")

    elif df.empty:
        st.warning("The uploaded dataset is empty.")

    else:
        # Clean review text
        df["review"] = df["review"].fillna("").astype(str).str.strip()

        # Predict sentiment using trained ML model
        df["predicted_sentiment"] = "Not Available"

        valid_reviews = df["review"] != ""

        with st.spinner("Predicting customer sentiment using ML model..."):

            if valid_reviews.any():
                df.loc[valid_reviews, "predicted_sentiment"] = (
                    model.predict(df.loc[valid_reviews, "review"].tolist())
                )

        st.success("Sentiment prediction completed!")

        # Count sentiment categories
        positive = (df["predicted_sentiment"] == "Positive").sum()
        negative = (df["predicted_sentiment"] == "Negative").sum()
        neutral = (df["predicted_sentiment"] == "Neutral").sum()

        classified_count = positive + negative + neutral

        # Dashboard overview
        st.subheader("Dashboard Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Reviews", len(df))
        col2.metric("Positive Reviews", positive)
        col3.metric("Negative Reviews", negative)
        col4.metric("Neutral Reviews", neutral)

        # Sentiment distribution
        if classified_count > 0:

            st.subheader("Sentiment Distribution")

            sentiment_data = pd.DataFrame({
                "Sentiment": ["Positive", "Negative", "Neutral"],
                "Count": [positive, negative, neutral]
            })

            fig = px.pie(
                sentiment_data,
                names="Sentiment",
                values="Count",
                title="Customer Sentiment Breakdown",
                hole=0.4
            )

            st.plotly_chart(fig, width="stretch")

            # Sentiment percentage analysis
            st.subheader("Sentiment Percentage Analysis")

            sentiment_data["Percentage"] = (
                sentiment_data["Count"] / classified_count * 100
            )

            fig_percentage = px.bar(
                sentiment_data,
                x="Sentiment",
                y="Percentage",
                text="Percentage",
                title="Sentiment Percentage Distribution",
                labels={"Percentage": "Percentage (%)"}
            )

            fig_percentage.update_traces(
                texttemplate="%{text:.2f}%",
                textposition="outside"
            )

            st.plotly_chart(fig_percentage, width="stretch")

        else:
            st.warning("No valid review text available for sentiment prediction.")

        # Model evaluation against existing labels
        if "sentiment" in df.columns:

            st.subheader("Sentiment Model Evaluation")

            actual = (
                df["sentiment"]
                .fillna("")
                .astype(str)
                .str.strip()
                .str.title()
            )

            predicted = df["predicted_sentiment"]

            valid_labels = ["Positive", "Negative", "Neutral"]

            mask = (
                actual.isin(valid_labels)
                & predicted.isin(valid_labels)
            )

            if mask.sum() > 0:

                agreement = accuracy_score(
                    actual[mask],
                    predicted[mask]
                )

                st.metric(
                    "Agreement with Existing Sentiment Labels",
                    f"{agreement * 100:.2f}%"
                )

                report = classification_report(
                    actual[mask],
                    predicted[mask],
                    labels=valid_labels,
                    zero_division=0,
                    output_dict=True
                )

                st.write("Classification Report")

                st.dataframe(
                    pd.DataFrame(report).transpose(),
                    width="stretch"
                )

                st.caption(
                    "This comparison measures agreement with the labels "
                    "in the uploaded dataset. It is not the model's "
                    "independent test accuracy."
                )

            else:
                st.info(
                    "No valid existing sentiment labels are available "
                    "for comparison."
                )

        # Category-wise sentiment analysis
        if "category" in df.columns and classified_count > 0:

            st.subheader("Category-wise Sentiment Analysis")

            category_df = df[
                df["predicted_sentiment"].isin(
                    ["Positive", "Negative", "Neutral"]
                )
            ].copy()

            category_df = category_df.dropna(subset=["category"])

            if not category_df.empty:

                category_data = (
                    category_df.groupby(
                        ["category", "predicted_sentiment"]
                    )
                    .size()
                    .reset_index(name="Review Count")
                )

                fig_category = px.bar(
                    category_data,
                    x="category",
                    y="Review Count",
                    color="predicted_sentiment",
                    barmode="group",
                    title="Customer Sentiment by Product Category"
                )

                st.plotly_chart(fig_category, width="stretch")

        # Customer rating analysis
        if "rating" in df.columns:

            st.subheader("Customer Rating Analysis")

            rating_values = pd.to_numeric(
                df["rating"],
                errors="coerce"
            )

            rating_data = (
                rating_values.dropna()
                .value_counts()
                .sort_index()
                .reset_index()
            )

            rating_data.columns = ["Rating", "Review Count"]

            if not rating_data.empty:

                fig_rating = px.bar(
                    rating_data,
                    x="Rating",
                    y="Review Count",
                    title="Distribution of Customer Ratings",
                    text="Review Count"
                )

                st.plotly_chart(fig_rating, width="stretch")

            else:
                st.info("No valid rating values found.")

        # Business insights
        st.subheader("Business Insights")

        if classified_count > 0:

            most_common_sentiment = (
                df.loc[
                    df["predicted_sentiment"].isin(valid_labels),
                    "predicted_sentiment"
                ]
                .value_counts()
                .idxmax()
            )

            negative_percentage = (
                negative / classified_count * 100
            )

        else:
            most_common_sentiment = "Not available"
            negative_percentage = 0

        # Average rating
        if "rating" in df.columns:

            rating_values = pd.to_numeric(
                df["rating"],
                errors="coerce"
            )

            average_rating = rating_values.mean()

        else:
            average_rating = None

        # Most reviewed category
        if (
            "category" in df.columns
            and not df["category"].dropna().empty
        ):
            most_reviewed_category = (
                df["category"].mode().iloc[0]
            )
        else:
            most_reviewed_category = "Not available"

        insight_col1, insight_col2 = st.columns(2)

        insight_col1.metric(
            "Most Common Sentiment",
            most_common_sentiment
        )

        insight_col2.metric(
            "Negative Review Percentage",
            f"{negative_percentage:.2f}%"
        )

        insight_col3, insight_col4 = st.columns(2)

        if pd.notna(average_rating):
            insight_col3.metric(
                "Average Customer Rating",
                f"{average_rating:.2f}"
            )
        else:
            insight_col3.metric(
                "Average Customer Rating",
                "Not available"
            )

        insight_col4.metric(
            "Most Reviewed Category",
            str(most_reviewed_category)
        )

        # Customer review results
        st.subheader("Customer Review Results")

        selected_sentiment = st.selectbox(
            "Filter Reviews by Sentiment",
            ["All", "Positive", "Negative", "Neutral"]
        )

        if selected_sentiment == "All":
            filtered_df = df
        else:
            filtered_df = df[
                df["predicted_sentiment"] == selected_sentiment
            ]

        st.dataframe(
            filtered_df[
                ["review", "predicted_sentiment"]
            ],
            width="stretch"
        )

        st.write("Showing", len(filtered_df), "reviews")

        # Download filtered results
        csv = filtered_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Filtered Reviews",
            data=csv,
            file_name="filtered_sentiment_results.csv",
            mime="text/csv"
        )

else:
    st.info("Please upload a CSV or Excel file to get started.")


