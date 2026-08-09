
# ============================================================
# 🏠 HOUSE PRICE PREDICTION - MODERN STREAMLIT APP
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# PAGE SETTINGS
# ============================================================

st.set_page_config(
    page_title="Smart House Price Predictor",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM DESIGN
# ============================================================

st.markdown("""
<style>

.stApp {
    background: #f4f7fb;
}

/* Main title */
.hero {
    background: linear-gradient(
        135deg,
        #0f172a,
        #1d4ed8,
        #7c3aed
    );
    padding: 40px;
    border-radius: 25px;
    color: white;
    text-align: center;
    margin-bottom: 30px;
    box-shadow: 0px 12px 35px rgba(37,99,235,0.25);
}

.hero h1 {
    font-size: 48px;
    font-weight: 800;
    margin-bottom: 10px;
}

.hero p {
    font-size: 19px;
    opacity: 0.9;
}

/* Cards */
.card {
    background: white;
    padding: 22px;
    border-radius: 18px;
    box-shadow: 0 5px 20px rgba(15,23,42,0.08);
    border: 1px solid #e2e8f0;
}

.card-title {
    color: #64748b;
    font-size: 14px;
    font-weight: 600;
}

.card-value {
    color: #0f172a;
    font-size: 27px;
    font-weight: 800;
}

/* Prediction */
.prediction {
    background: linear-gradient(
        135deg,
        #059669,
        #10b981
    );
    color: white;
    padding: 35px;
    border-radius: 25px;
    text-align: center;
    box-shadow: 0px 12px 30px rgba(16,185,129,0.30);
    margin-top: 25px;
}

.prediction h1 {
    font-size: 50px;
    margin: 5px;
}

.prediction p {
    font-size: 17px;
}

/* Section headings */
.section {
    color: #0f172a;
    font-size: 30px;
    font-weight: 800;
    margin-top: 35px;
    margin-bottom: 15px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #0f172a,
        #1e3a8a
    );
}

[data-testid="stSidebar"] * {
    color: white !important;
}

/* Button */
.stButton > button {
    background: linear-gradient(
        90deg,
        #2563eb,
        #7c3aed
    );
    color: white;
    border: none;
    border-radius: 12px;
    padding: 14px;
    font-weight: 700;
    font-size: 17px;
}

.stButton > button:hover {
    background: linear-gradient(
        90deg,
        #1d4ed8,
        #6d28d9
    );
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# HERO SECTION
# ============================================================

st.markdown("""
<div class="hero">

<h1>🏡 Smart House Price Predictor</h1>

<p>
AI-powered property valuation dashboard using Machine Learning
</p>

</div>
""", unsafe_allow_html=True)


# ============================================================
# LOAD DATASET
# ============================================================
@st.cache_data
def load_dataset():
    possible_files = ["Housing.csv"]

    for filename in possible_files:
        try:
            data = pd.read_csv(filename)
            return data, filename
        except Exception:
            continue

    return None, None



df, dataset_name = load_dataset()


if df is None:

    st.error("❌ CSV dataset nahi mila.")

    st.info(
        "CSV file ko app.py ke same folder mein rakho."
    )

    st.stop()


# ============================================================
# TARGET COLUMN
# ============================================================

target_candidates = [
    "price",
    "Price",
    "PRICE",
    "house_price",
    "HousePrice",
    "SalePrice",
    "sale_price",
    "target"
]

target = None

for column in target_candidates:

    if column in df.columns:

        target = column

        break


if target is None:

    st.sidebar.header("🎯 Target Selection")

    target = st.sidebar.selectbox(
        "Price column select karo",
        df.columns
    )


# ============================================================
# CLEAN DATA
# ============================================================

data = df.copy()

data[target] = pd.to_numeric(
    data[target],
    errors="coerce"
)

data = data.dropna(
    subset=[target]
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🏡 Property Dashboard")

st.sidebar.markdown("---")

st.sidebar.write(
    f"📁 **Dataset:** {dataset_name}"
)

st.sidebar.write(
    f"📊 **Records:** {len(data):,}"
)

st.sidebar.write(
    f"🎯 **Target:** {target}"
)

st.sidebar.markdown("---")

st.sidebar.subheader("🤖 Machine Learning")

st.sidebar.info(
    "Random Forest Regression"
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Smart House Price Predictor\n\n"
    "Built with Python + Scikit-learn + Streamlit"
)


# ============================================================
# DATASET STATISTICS
# ============================================================

st.markdown(
    '<div class="section">📊 Property Market Overview</div>',
    unsafe_allow_html=True
)

c1, c2, c3, c4 = st.columns(4)


with c1:

    st.markdown(
        f"""
        <div class="card">

        <div class="card-title">
        🏘️ TOTAL PROPERTIES
        </div>

        <div class="card-value">
        {len(data):,}
        </div>

        </div>
        """,
        unsafe_allow_html=True
    )


with c2:

    st.markdown(
        f"""
        <div class="card">

        <div class="card-title">
        💰 AVERAGE PRICE
        </div>

        <div class="card-value">
        ₹ {data[target].mean():,.0f}
        </div>

        </div>
        """,
        unsafe_allow_html=True
    )


with c3:

    st.markdown(
        f"""
        <div class="card">

        <div class="card-title">
        🔥 MAXIMUM PRICE
        </div>

        <div class="card-value">
        ₹ {data[target].max():,.0f}
        </div>

        </div>
        """,
        unsafe_allow_html=True
    )


with c4:

    st.markdown(
        f"""
        <div class="card">

        <div class="card-title">
        📉 MINIMUM PRICE
        </div>

        <div class="card-value">
        ₹ {data[target].min():,.0f}
        </div>

        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# DATA INFORMATION
# ============================================================

st.markdown(
    '<div class="section">🔎 Property Dataset</div>',
    unsafe_allow_html=True
)

tab1, tab2, tab3 = st.tabs(
    [
        "📋 Data Preview",
        "📊 Statistics",
        "🧹 Data Quality"
    ]
)


with tab1:

    st.dataframe(
        data.head(20),
        use_container_width=True
    )


with tab2:

    st.dataframe(
        data.describe().T,
        use_container_width=True
    )


with tab3:

    missing = (
        data.isnull()
        .sum()
        .reset_index()
    )

    missing.columns = [
        "Feature",
        "Missing Values"
    ]

    st.dataframe(
        missing,
        use_container_width=True
    )


# ============================================================
# MACHINE LEARNING DATA
# ============================================================

X = data.drop(
    columns=[target]
)

y = data[target]


numeric_features = (
    X.select_dtypes(
        include=np.number
    )
    .columns
    .tolist()
)


categorical_features = (
    X.select_dtypes(
        include=["object", "category", "bool"]
    )
    .columns
    .tolist()
)


# ============================================================
# PREPROCESSING
# ============================================================

numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        )
    ]
)


categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),

        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ]
)


preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_pipeline,
            numeric_features
        ),

        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ]
)


# ============================================================
# RANDOM FOREST MODEL
# ============================================================

model = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),

        (
            "model",
            RandomForestRegressor(
                n_estimators=200,
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)


# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# ============================================================
# TRAINING
# ============================================================

with st.spinner(
    "🤖 Training AI model..."
):

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_test
    )


# ============================================================
# MODEL PERFORMANCE
# ============================================================

mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)

r2 = r2_score(
    y_test,
    predictions
)


st.markdown(
    '<div class="section">🤖 AI Model Performance</div>',
    unsafe_allow_html=True
)

m1, m2, m3 = st.columns(3)


with m1:

    st.metric(
        "🎯 R² Accuracy",
        f"{r2:.2%}"
    )


with m2:

    st.metric(
        "📉 Mean Absolute Error",
        f"₹ {mae:,.0f}"
    )


with m3:

    st.metric(
        "📊 RMSE",
        f"₹ {rmse:,.0f}"
    )


# ============================================================
# VISUAL ANALYTICS
# ============================================================

st.markdown(
    '<div class="section">📈 Visual Property Analytics</div>',
    unsafe_allow_html=True
)


chart1, chart2 = st.columns(2)


# PRICE DISTRIBUTION

with chart1:

    st.subheader("💰 Price Distribution")

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    sns.histplot(
        data[target],
        kde=True,
        color="#2563eb",
        ax=ax
    )

    ax.set_title(
        "House Price Distribution"
    )

    ax.set_xlabel(
        "Price"
    )

    ax.set_ylabel(
        "Number of Properties"
    )

    st.pyplot(fig)

    plt.close(fig)


# ACTUAL VS PREDICTED

with chart2:

    st.subheader(
        "🎯 Actual vs Predicted Price"
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.scatter(
        y_test,
        predictions,
        color="#7c3aed",
        alpha=0.65
    )

    minimum = min(
        y_test.min(),
        predictions.min()
    )

    maximum = max(
        y_test.max(),
        predictions.max()
    )

    ax.plot(
        [minimum, maximum],
        [minimum, maximum],
        color="#ef4444",
        linewidth=2
    )

    ax.set_xlabel(
        "Actual Price"
    )

    ax.set_ylabel(
        "Predicted Price"
    )

    st.pyplot(fig)

    plt.close(fig)


# ============================================================
# CORRELATION HEATMAP
# ============================================================

numeric_data = data.select_dtypes(
    include=np.number
)


if numeric_data.shape[1] >= 2:

    st.subheader(
        "🔥 Feature Correlation Heatmap"
    )

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    sns.heatmap(
        numeric_data.corr(),
        cmap="coolwarm",
        annot=True,
        fmt=".2f",
        ax=ax
    )

    st.pyplot(fig)

    plt.close(fig)


# ============================================================
# HOUSE PRICE PREDICTION
# ============================================================

st.markdown(
    '<div class="section">🏠 Property Price Prediction</div>',
    unsafe_allow_html=True
)

st.write(
    "👇 Property details enter karke estimated market price dekho."
)


user_input = {}


input_columns = st.columns(2)


for index, column in enumerate(X.columns):

    with input_columns[index % 2]:

        # Numeric feature

        if column in numeric_features:

            minimum = float(
                X[column].min()
            )

            maximum = float(
                X[column].max()
            )

            median = float(
                X[column].median()
            )

            if minimum == maximum:

                user_input[column] = st.number_input(
                    f"🏷️ {column}",
                    value=median
                )

            else:

                user_input[column] = st.number_input(
                    f"🏷️ {column}",
                    min_value=minimum,
                    max_value=maximum,
                    value=median
                )

        # Categorical feature

        else:

            values = (
                X[column]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            if values:

                user_input[column] = st.selectbox(
                    f"🏷️ {column}",
                    values
                )

            else:

                user_input[column] = ""


# ============================================================
# PREDICT BUTTON
# ============================================================

st.markdown("")


if st.button(
    "🚀 ESTIMATE HOUSE PRICE",
    use_container_width=True
):

    input_df = pd.DataFrame(
        [user_input]
    )

    try:

        predicted_price = model.predict(
            input_df
        )[0]


        # Prediction card

        st.markdown(
            f"""
            <div class="prediction">

            <p>🏡 ESTIMATED PROPERTY VALUE</p>

            <h1>
            ₹ {predicted_price:,.0f}
            </h1>

            <p>
            AI-generated estimate based on the
            property characteristics you entered.
            </p>

            </div>
            """,
            unsafe_allow_html=True
        )


        # Property summary

        st.markdown(
            '<div class="section">📋 Property Summary</div>',
            unsafe_allow_html=True
        )

        summary_columns = st.columns(3)

        items = list(
            user_input.items()
        )

        for index, (feature, value) in enumerate(
            items
        ):

            with summary_columns[index % 3]:

                st.info(
                    f"**{feature}**\n\n{value}"
                )


        st.success(
            "✅ Prediction successfully generated!"
        )

        st.balloons()


    except Exception as error:

        st.error(
            f"❌ Prediction error: {error}"
        )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div style="
        text-align:center;
        color:#64748b;
        padding:20px;
    ">

    <h3>🏡 Smart House Price Predictor</h3>

    <p>
    Machine Learning • Python • Scikit-learn • Streamlit
    </p>

    <p>
    Developed as a House Price Prediction ML Project
    </p>

    </div>
    """,
    unsafe_allow_html=True
)

