
import streamlit as st
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Page configuration
st.set_page_config(
    page_title="Breast Cancer AI",
    page_icon="🔬",
    layout="wide"
)


# Custom colourful styling
st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F4F0FF;
}

/* Main headings */
h1, h2, h3 {
    color: #563D7C !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #E8DFF8;
}

/* Sidebar text */
section[data-testid="stSidebar"] * {
    color: #3D285E;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #DED1F2;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0 3px 10px rgba(86, 61, 124, 0.08);
}

/* Metric values */
div[data-testid="stMetricValue"] {
    color: #563D7C;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button {
    background-color: #20B2AA;
    color: white;
    border: none;
    border-radius: 12px;
    font-weight: bold;
    padding: 10px 20px;
}

/* Button hover */
.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #168C86;
    color: white;
    border: 1px solid #168C86;
}

/* Input fields */
.stNumberInput input {
    background-color: #FFFFFF;
    border: 1px solid #C9B8E8;
    border-radius: 8px;
}

/* Expanders */
div[data-testid="stExpander"] {
    background-color: #FFFFFF;
    border: 1px solid #DED1F2;
    border-radius: 12px;
}

/* Info messages */
div[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Footer */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

""", unsafe_allow_html=True)

# Load dataset
data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2,
    random_state=42, stratify=y
)

# Train model
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=2000)
)

model.fit(X_train, y_train)

accuracy = accuracy_score(y_test, model.predict(X_test))

# Sidebar
st.sidebar.title("🔬 Breast Cancer AI")
st.sidebar.markdown("---")
st.sidebar.write("Machine Learning Dashboard")
st.sidebar.write("Model: Logistic Regression")
st.sidebar.metric("Model Accuracy", f"{accuracy * 100:.2f}%")
st.sidebar.markdown("---")
st.sidebar.info(
    "Educational project using the "
    "Wisconsin Breast Cancer dataset."
)

# Main dashboard
st.markdown(
    '<div class="main-title">Breast Cancer Prediction System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">An Explainable Machine Learning Demonstration</div>',
    unsafe_allow_html=True
)

st.markdown("---")

# Dashboard metrics
col1, col2, col3 = st.columns(3)

col1.metric("Dataset Samples", len(X))
col2.metric("Input Features", X.shape[1])
col3.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

st.markdown("---")

st.subheader("📋 Tumour Measurements")

st.write(
    "Enter the 30 feature measurements below. "
    "Default values are provided for demonstration."
)

# Group the 30 features
feature_groups = {
    "Mean Features": list(X.columns[:10]),
    "Standard Error Features": list(X.columns[10:20]),
    "Worst Features": list(X.columns[20:30])
}

user_input = {}

with st.form("prediction_form"):

    for group_name, features in feature_groups.items():

        with st.expander(group_name, expanded=True):

            cols = st.columns(2)

            for i, feature in enumerate(features):

                with cols[i % 2]:
                    user_input[feature] = st.number_input(
                        feature,
                        min_value=float(X[feature].min()),
                        max_value=float(X[feature].max()),
                        value=float(X[feature].median()),
                        format="%.4f"
                    )

    submitted = st.form_submit_button(
        "🔍 Analyse Measurements",
        use_container_width=True
    )

# Prediction
if submitted:

    input_df = pd.DataFrame([user_input])

    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]

    st.markdown("---")
    st.subheader("📊 Prediction Results")

    if prediction == 0:
        st.error("Model prediction: MALIGNANT")
        st.write(
            f"Estimated malignant probability: "
            f"{probabilities[0] * 100:.2f}%"
        )
    else:
        st.success("Model prediction: BENIGN")
        st.write(
            f"Estimated benign probability: "
            f"{probabilities[1] * 100:.2f}%"
        )

    st.caption(
        "Educational demonstration only. This model is not "
        "validated for medical diagnosis. Do not use its "
        "predictions to make healthcare decisions."
    )

else:
    st.info("Enter measurements and click Analyse Measurements.")

st.markdown("---")
st.caption("Breast Cancer Prediction | Machine Learning Project")
