# full_dashboard_modern_ui.py

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import boto3
import io

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import accuracy_score, confusion_matrix, r2_score

import seaborn as sns
import matplotlib.pyplot as plt

from openai import OpenAI
from streamlit_option_menu import option_menu

# -----------------------------------
# AWS S3 CONFIGURATION
# -----------------------------------

AWS_ACCESS_KEY = "AKIASCPGV5QQQFF6NZLD"
AWS_SECRET_KEY = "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"
AWS_REGION = "eu-north-1"
BUCKET_NAME = "ai-analytics-dataset-storage"

s3 = boto3.client(
    "s3",
    aws_access_key_id=AWS_ACCESS_KEY,
    aws_secret_access_key=AWS_SECRET_KEY,
    region_name=AWS_REGION
)

# -----------------------------------
# OpenRouter AI CLIENT
# -----------------------------------

client = OpenAI(
    api_key="YOUR_OPENROUTER_API_KEY",
    base_url="https://openrouter.ai/api/v1"
)

# -----------------------------------
# STREAMLIT CONFIG
# -----------------------------------

st.set_page_config(
    page_title="AI Driven Analytics",
    page_icon="🚀",
    layout="wide"
)

# -----------------------------------
# SIDEBAR
# -----------------------------------

with st.sidebar:

    st.image("https://cdn-icons-png.flaticon.com/512/1055/1055644.png", width=80)
    st.title("AI Driven Analytics 🚀")

    selected = option_menu(
        "Navigation",
        ["🏠 Home", "🧹 Preprocessing", "📊 Visualization", "🤖 Model Building", "💡 AI Insights"],
        icons=["house", "tools", "bar-chart", "cpu", "lightbulb"],
        default_index=0
    )

    uploaded_file = st.file_uploader(
        "📂 Upload CSV/Excel file",
        type=["csv", "xlsx"]
    )

# -----------------------------------
# HERO SECTION
# -----------------------------------

st.markdown(
"""
<div style="background:linear-gradient(90deg,#6a0dad,#9b30ff);
padding:40px;border-radius:15px;text-align:center;margin-bottom:30px">
<h1 style="color:white;">🚀 AI Driven Analytics Dashboard</h1>
<p style="color:white;font-size:18px">
Unlock insights, visualize trends and build predictive models
</p>
</div>
""",
unsafe_allow_html=True
)

# -----------------------------------
# HOME PAGE
# -----------------------------------

if selected == "🏠 Home":

    st.subheader("👋 Welcome to AI Driven Analytics")
    st.write("Upload your dataset from the sidebar to begin analysis.")

# -----------------------------------
# DATA LOADING USING S3
# -----------------------------------

elif uploaded_file:

    file_name = uploaded_file.name

    # Upload file to S3
    s3.upload_fileobj(uploaded_file, BUCKET_NAME, file_name)

    st.success("✅ File uploaded to Amazon S3 successfully")

    # Read file from S3
    obj = s3.get_object(Bucket=BUCKET_NAME, Key=file_name)

    if file_name.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(obj["Body"].read()))
    else:
        df = pd.read_excel(io.BytesIO(obj["Body"].read()))

    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    categorical_cols = df.select_dtypes(include=['object']).columns

# -----------------------------------
# PREPROCESSING
# -----------------------------------

    if selected == "🧹 Preprocessing":

        st.title("🧹 Data Preprocessing")

        st.subheader("Dataset Preview")
        st.dataframe(df.head())

        st.subheader("Duplicate Check")

        duplicates = df.duplicated().sum()

        if duplicates == 0:
            st.success("No duplicates found")
        else:
            st.warning(f"{duplicates} duplicate rows found")
            df = df.drop_duplicates()

        st.subheader("Missing Values")

        st.dataframe(df.isnull().sum())

        for col in numeric_cols:
            df[col] = df[col].fillna(df[col].mean())

        for col in categorical_cols:
            df[col] = df[col].fillna(df[col].mode()[0])

        st.success("Missing values handled")

# -----------------------------------
# VISUALIZATION
# -----------------------------------

    elif selected == "📊 Visualization":

        st.title("📊 Data Visualization")

        if len(numeric_cols) > 0:

            column = st.selectbox("Select column", numeric_cols)

            fig = px.histogram(
                df,
                x=column,
                template="plotly_dark"
            )

            st.plotly_chart(fig, use_container_width=True)

        if len(numeric_cols) > 1:

            fig = px.scatter(
                df,
                x=numeric_cols[0],
                y=numeric_cols[1],
                template="plotly_dark"
            )

            st.plotly_chart(fig, use_container_width=True)

# -----------------------------------
# MODEL BUILDING
# -----------------------------------

    elif selected == "🤖 Model Building":

        st.title("🤖 Automated Model Training")

        target = st.selectbox("Select Target Column", df.columns)

        X = df.drop(columns=[target])
        y = df[target]

        X = pd.get_dummies(X)

        is_classification = y.dtype == "object" or len(y.unique()) < 20

        if is_classification:
            le = LabelEncoder()
            y = le.fit_transform(y)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        scaler = StandardScaler()

        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        models = {

            "Random Forest":
                RandomForestClassifier() if is_classification else RandomForestRegressor(),

            "Logistic / Linear Regression":
                LogisticRegression(max_iter=1000) if is_classification else LinearRegression(),

            "Decision Tree":
                DecisionTreeClassifier() if is_classification else DecisionTreeRegressor()

        }

        best_model = None
        best_score = -1

        for name, model in models.items():

            model.fit(X_train, y_train)

            pred = model.predict(X_test)

            st.subheader(name)

            if is_classification:

                score = accuracy_score(y_test, pred)

                st.write("Accuracy:", score)

                cm = confusion_matrix(y_test, pred)

                fig, ax = plt.subplots()

                sns.heatmap(cm, annot=True, fmt="d", cmap="Purples", ax=ax)

                st.pyplot(fig)

            else:

                score = r2_score(y_test, pred)

                st.write("R2 Score:", score)

            if score > best_score:
                best_score = score
                best_model = name

        st.success(f"Best Model: {best_model} (Score {best_score:.3f})")

# -----------------------------------
# AI INSIGHTS
# -----------------------------------

    elif selected == "💡 AI Insights":

        st.title("💡 AI Generated Insights")

        st.write(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")

        st.subheader("Column Insights")

        for col in df.columns:
            st.write(f"{col} → Unique values: {df[col].nunique()}")

        if st.button("Generate AI Insight"):

            summary = df.describe().transpose().to_string()
            sample = df.head(10).to_string()

            prompt = f"""
Analyze this dataset and provide insights.

Summary:
{summary}

Sample:
{sample}
"""

            response = client.chat.completions.create(
                model="openai/gpt-4o-mini",
                messages=[
                    {"role":"system","content":"You are a data analyst"},
                    {"role":"user","content":prompt}
                ],
                max_tokens=700
            )

            insight = response.choices[0].message.content

            st.success("Insight Generated")

            st.write(insight)

# -----------------------------------
# FALLBACK
# -----------------------------------

else:

    st.warning("⬆️ Please upload a CSV or Excel dataset to start.")
