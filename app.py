
import streamlit as st
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Page configuration
st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 Breast Cancer Prediction System")
st.write("An educational machine learning application.")

# Load dataset
data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=2000)
)

model.fit(X_train, y_train)

st.subheader("Enter tumour measurements")

st.info("Enter all 30 feature measurements to generate a demonstration prediction.")

# Input fields
user_input = {}

with st.form("prediction_form"):

    for feature in X.columns:
        user_input[feature] = st.number_input(
            feature,
            min_value=float(X[feature].min()),
            max_value=float(X[feature].max()),
            value=float(X[feature].median()),
            format="%.4f"
        )

    submitted = st.form_submit_button("Predict")

# Prediction
if submitted:

    input_df = pd.DataFrame([user_input])

    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]

    st.subheader("Prediction Result")

    if prediction == 0:
        st.error("Model prediction: Malignant")
        st.write(
            f"Estimated malignant probability: "
            f"{probabilities[0] * 100:.2f}%"
        )

    else:
        st.success("Model prediction: Benign")
        st.write(
            f"Estimated benign probability: "
            f"{probabilities[1] * 100:.2f}%"
        )

    st.caption(
        "Educational demonstration only. "
        "This model is not validated for medical diagnosis. "
        "Consult a qualified healthcare professional for medical advice."
    )
