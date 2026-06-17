import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Universal Data Analyzer",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Universal Data Analysis & Visualization Tool")

uploaded_file = st.file_uploader(
    "Upload your CSV Dataset",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.success("Dataset Loaded Successfully!")

    # Dataset Preview
    st.header("📄 Dataset Preview")
    st.dataframe(df.head())

    # Dataset Information
    st.header("ℹ Dataset Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing Values", df.isnull().sum().sum())

    # Data Types
    st.subheader("Column Data Types")
    st.dataframe(
        pd.DataFrame({
            "Column": df.columns,
            "Datatype": df.dtypes.astype(str)
        })
    )

    # Missing Values
    st.header("🔍 Missing Value Analysis")

    missing = df.isnull().sum()

    if missing.sum() > 0:
        st.dataframe(
            missing[missing > 0].reset_index().rename(
                columns={"index": "Column", 0: "Missing Values"}
            )
        )
    else:
        st.success("No Missing Values Found")

    # Summary Statistics
    st.header("📈 Statistical Summary")
    st.dataframe(df.describe(include="all"))

    # Correlation Heatmap
    st.header("🔥 Correlation Heatmap")

    numeric_df = df.select_dtypes(include=np.number)

    if len(numeric_df.columns) > 1:
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(
            numeric_df.corr(),
            annot=True,
            cmap="coolwarm",
            ax=ax
        )
        st.pyplot(fig)
    else:
        st.warning("Need at least 2 numeric columns.")

    # Visualization Section
    st.header("📊 Interactive Visualizations")

    viz_type = st.selectbox(
        "Choose Visualization",
        [
            "Histogram",
            "Box Plot",
            "Scatter Plot",
            "Bar Chart",
            "Pie Chart"
        ]
    )

    if viz_type == "Histogram":
        column = st.selectbox(
            "Select Numeric Column",
            numeric_df.columns
        )

        fig = px.histogram(
            df,
            x=column,
            title=f"Histogram of {column}"
        )
        st.plotly_chart(fig, use_container_width=True)

    elif viz_type == "Box Plot":
        column = st.selectbox(
            "Select Numeric Column",
            numeric_df.columns
        )

        fig = px.box(
            df,
            y=column,
            title=f"Box Plot of {column}"
        )
        st.plotly_chart(fig, use_container_width=True)

    elif viz_type == "Scatter Plot":

        if len(numeric_df.columns) >= 2:

            x_col = st.selectbox(
                "Select X Axis",
                numeric_df.columns
            )

            y_col = st.selectbox(
                "Select Y Axis",
                numeric_df.columns,
                index=min(1, len(numeric_df.columns)-1)
            )

            fig = px.scatter(
                df,
                x=x_col,
                y=y_col,
                title=f"{x_col} vs {y_col}"
            )

            st.plotly_chart(fig, use_container_width=True)

        else:
            st.warning("Need at least 2 numeric columns.")

    elif viz_type == "Bar Chart":

        cat_cols = df.select_dtypes(
            include=["object", "category"]
        ).columns

        if len(cat_cols) > 0:

            col = st.selectbox(
                "Select Categorical Column",
                cat_cols
            )

            counts = df[col].value_counts().reset_index()
            counts.columns = [col, "Count"]

            fig = px.bar(
                counts,
                x=col,
                y="Count",
                title=f"{col} Distribution"
            )

            st.plotly_chart(fig, use_container_width=True)

        else:
            st.warning("No categorical columns found.")

    elif viz_type == "Pie Chart":

        cat_cols = df.select_dtypes(
            include=["object", "category"]
        ).columns

        if len(cat_cols) > 0:

            col = st.selectbox(
                "Select Categorical Column",
                cat_cols
            )

            counts = df[col].value_counts().reset_index()
            counts.columns = [col, "Count"]

            fig = px.pie(
                counts,
                names=col,
                values="Count",
                title=f"{col} Distribution"
            )

            st.plotly_chart(fig, use_container_width=True)

        else:
            st.warning("No categorical columns found.")

    # Clean Dataset Option
    st.header("🧹 Data Cleaning")

    if st.button("Remove Missing Values"):
        cleaned_df = df.dropna()

        st.success(
            f"Rows after cleaning: {cleaned_df.shape[0]}"
        )

        st.dataframe(cleaned_df.head())

        csv = cleaned_df.to_csv(index=False)

        st.download_button(
            "⬇ Download Cleaned Dataset",
            csv,
            file_name="cleaned_dataset.csv",
            mime="text/csv"
        )

else:
    st.info("Upload a CSV file to start analysis.")