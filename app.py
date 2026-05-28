import os
import pickle

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)

# =========================================
# PAGE CONFIG
# =========================================

st.set_page_config(
    page_title="Diamond Price Prediction",
    page_icon="💎",
    layout="wide"
)

# =========================================
# CUSTOM CSS
# =========================================

st.markdown("""
<style>

.main {
    background-color: #0E1117;
    color: white;
}

h1, h2, h3 {
    color: #00F5FF;
}

.stButton>button {
    background-color: #00F5FF;
    color: black;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
    font-weight: bold;
}

.stSlider > div > div > div > div {
    background-color: #00F5FF;
}

.prediction-box {
    padding: 25px;
    border-radius: 12px;
    background-color: #111827;
    text-align: center;
    font-size: 24px;
    font-weight: bold;
    color: white;
    margin-top: 20px;
}

</style>
""", unsafe_allow_html=True)

# =========================================
# TITLE
# =========================================

st.title("💎 Diamond Price Prediction")

st.markdown("---")

# =========================================
# LOAD DATASET
# =========================================

df = pd.read_csv(
    "data/Diamond Price Prediction.csv"
)

# =========================================
# DATA PREVIEW
# =========================================

st.subheader("📊 Dataset Preview")

st.dataframe(
    df.head()
)

# =========================================
# DATASET STATISTICS
# =========================================

st.subheader("📋 Dataset Statistics")

st.dataframe(
    df.describe()
)

# =========================================
# CHECK NULL VALUES
# =========================================

st.subheader("🔍 Missing Values")

st.write(
    df.isnull().sum()
)

# =========================================
# RENAME COLUMNS
# =========================================

df.columns = [

    "carat",

    "cut",

    "color",

    "clarity",

    "depth",

    "table",

    "price",

    "x",

    "y",

    "z"
]

# =========================================
# LABEL ENCODING
# =========================================

le_cut = LabelEncoder()
le_color = LabelEncoder()
le_clarity = LabelEncoder()

df["cut"] = le_cut.fit_transform(
    df["cut"]
)

df["color"] = le_color.fit_transform(
    df["color"]
)

df["clarity"] = le_clarity.fit_transform(
    df["clarity"]
)

# =========================================
# SIDEBAR HYPERPARAMETERS
# =========================================

st.sidebar.header("⚙️ Hyperparameters")

n_estimators = st.sidebar.slider(
    "Number of Trees",
    10,
    500,
    100
)

max_depth = st.sidebar.slider(
    "Max Depth",
    1,
    50,
    10
)

min_samples_split = st.sidebar.slider(
    "Min Samples Split",
    2,
    10,
    2
)

min_samples_leaf = st.sidebar.slider(
    "Min Samples Leaf",
    1,
    10,
    1
)

criterion = st.sidebar.selectbox(
    "Criterion",
    ["squared_error", "friedman_mse"]
)

test_size = st.sidebar.slider(
    "Test Size",
    0.1,
    0.4,
    0.2
)

random_state = st.sidebar.slider(
    "Random State",
    1,
    100,
    42
)

# =========================================
# FEATURES & TARGET
# =========================================

x = df.drop(
    "price",
    axis=1
)

y = df["price"]

# =========================================
# TRAIN TEST SPLIT
# =========================================

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=test_size,
    random_state=random_state
)

# =========================================
# MODEL
# =========================================

model = RandomForestRegressor(

    n_estimators=n_estimators,

    max_depth=max_depth,

    min_samples_split=min_samples_split,

    min_samples_leaf=min_samples_leaf,

    criterion=criterion,

    random_state=random_state
)

# =========================================
# TRAIN MODEL
# =========================================

model.fit(
    x_train,
    y_train
)

# =========================================
# SAVE MODEL
# =========================================

os.makedirs(
    "models",
    exist_ok=True
)

with open(
    "models/random_forest_regressor.pkl",
    "wb"
) as f:

    pickle.dump(model, f)

# =========================================
# LOAD MODEL
# =========================================

with open(
    "models/random_forest_regressor.pkl",
    "rb"
) as f:

    loaded_model = pickle.load(f)

# =========================================
# PREDICTIONS
# =========================================

y_pred = loaded_model.predict(
    x_test
)

# =========================================
# MODEL PERFORMANCE
# =========================================

r2 = r2_score(
    y_test,
    y_pred
)

mse = mean_squared_error(
    y_test,
    y_pred
)

mae = mean_absolute_error(
    y_test,
    y_pred
)

st.subheader("📊 Model Performance")

c1, c2, c3 = st.columns(3)

c1.metric(
    "R² Score",
    f"{r2:.4f}"
)

c2.metric(
    "MSE",
    f"{mse:.2f}"
)

c3.metric(
    "MAE",
    f"{mae:.2f}"
)

# =========================================
# CORRELATION HEATMAP
# =========================================

st.subheader("🔥 Correlation Heatmap")

numeric_df = df.select_dtypes(
    include=np.number
)

fig_corr, ax_corr = plt.subplots(
    figsize=(12,8)
)

sns.heatmap(
    numeric_df.corr(),
    cmap="coolwarm",
    ax=ax_corr
)

st.pyplot(fig_corr)

# =========================================
# FEATURE IMPORTANCE
# =========================================

st.subheader("🌟 Feature Importance")

importance = pd.DataFrame({

    "Feature": x.columns,

    "Importance": loaded_model.feature_importances_

})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

fig_imp, ax_imp = plt.subplots(
    figsize=(8,6)
)

sns.barplot(
    data=importance,
    x="Importance",
    y="Feature",
    ax=ax_imp
)

st.pyplot(fig_imp)

# =========================================
# ACTUAL VS PREDICTED
# =========================================

st.subheader("📉 Actual vs Predicted")

fig_ap, ax_ap = plt.subplots(
    figsize=(6,4)
)

ax_ap.scatter(
    y_test,
    y_pred,
    alpha=0.6
)

ax_ap.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red"
)

ax_ap.set_xlabel("Actual Price")

ax_ap.set_ylabel("Predicted Price")

st.pyplot(fig_ap)

# =========================================
# ERROR DISTRIBUTION
# =========================================

st.subheader("🔥 Error Distribution")

errors = y_test - y_pred

fig_err, ax_err = plt.subplots(
    figsize=(6,4)
)

sns.histplot(
    errors,
    bins=30,
    kde=True,
    ax=ax_err
)

st.pyplot(fig_err)

# =========================================
# PREDICTION SECTION
# =========================================

st.markdown("---")

st.subheader("📝 Predict Diamond Price")

# =========================================
# USER INPUTS
# =========================================

carat = st.slider(
    "Carat (Weight of Diamond)",
    float(x["carat"].min()),
    float(x["carat"].max()),
    0.5
)

depth = st.slider(
    "Depth",
    float(x["depth"].min()),
    float(x["depth"].max()),
    60.0
)

table = st.slider(
    "Table",
    float(x["table"].min()),
    float(x["table"].max()),
    55.0
)

x_val = st.slider(
    "X (Length)",
    float(x["x"].min()),
    float(x["x"].max()),
    5.0
)

y_val = st.slider(
    "Y (Width)",
    float(x["y"].min()),
    float(x["y"].max()),
    5.0
)

z_val = st.slider(
    "Z (Depth)",
    float(x["z"].min()),
    float(x["z"].max()),
    3.0
)

cut = st.selectbox(
    "Cut Quality",
    le_cut.classes_
)

color = st.selectbox(
    "Color",
    le_color.classes_
)

clarity = st.selectbox(
    "Clarity",
    le_clarity.classes_
)

# =========================================
# ENCODE INPUTS
# =========================================

cut_encoded = le_cut.transform(
    [cut]
)[0]

color_encoded = le_color.transform(
    [color]
)[0]

clarity_encoded = le_clarity.transform(
    [clarity]
)[0]

# =========================================
# INPUT DATAFRAME
# =========================================

input_df = pd.DataFrame([{

    "carat": carat,

    "cut": cut_encoded,

    "color": color_encoded,

    "clarity": clarity_encoded,

    "depth": depth,

    "table": table,

    "x": x_val,

    "y": y_val,

    "z": z_val

}])

# =========================================
# PREDICT BUTTON
# =========================================

if st.button("Predict Price"):

    prediction = loaded_model.predict(
        input_df
    )[0]

    st.markdown("---")

    st.markdown(f"""
    <div class="prediction-box">
        💰 Predicted Diamond Price
        <br><br>
        ${prediction:,.2f}
    </div>
    """, unsafe_allow_html=True)