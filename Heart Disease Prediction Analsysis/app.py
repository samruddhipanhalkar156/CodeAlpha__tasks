# app.py
import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

# -------------------------
# Paths
# -------------------------
MODELS_DIR = Path("Models")
RESULTS_DIR = Path("Model Results")

# Load results
results_files = list(RESULTS_DIR.glob("model_results_*.xlsx"))
metrics_df = pd.read_excel(results_files[-1]) if results_files else pd.DataFrame()

# Load scaler
scaler_path = MODELS_DIR / "scaler.pkl"
if not scaler_path.exists():
    st.error("❌ scaler.pkl not found! Please run main.py first.")
    st.stop()
else:
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

# Models available (Binary)
MODEL_PATHS = {
    "Logistic Regression": MODELS_DIR / "LogisticRegression_binary.pkl",
    "SVM": MODELS_DIR / "SVM_binary.pkl",
    "Random Forest": MODELS_DIR / "RandomForest_binary.pkl",
    "XGBoost": MODELS_DIR / "XGBoost_binary.pkl",
}

# Multiclass models (used internally, not shown in metrics)
MULTICLASS_PATHS = {
    "Logistic Regression": MODELS_DIR / "LogisticRegression_multiclass.pkl",
    "SVM": MODELS_DIR / "SVM_multiclass.pkl",
    "Random Forest": MODELS_DIR / "RandomForest_multiclass.pkl",
    "XGBoost": MODELS_DIR / "XGBoost_multiclass.pkl",
}

# -------------------------
# UI
# -------------------------
st.set_page_config(page_title="❤️ Heart Disease Prediction", layout="wide")

st.title("❤️ Heart Disease Prediction System")

# -------------------------
# Model selection
# -------------------------
model_choice = st.selectbox("Choose a trained model:", list(MODEL_PATHS.keys()))

# Show ONLY Binary metrics
if not metrics_df.empty:
    st.write("### Model Metrics (Binary Classification Only)")
    binary_metrics = metrics_df[
        (metrics_df["Model"] == model_choice.replace(" ", "")) & 
        (metrics_df["Task"] == "binary")
    ]
    st.dataframe(binary_metrics)

# Load models
with open(MODEL_PATHS[model_choice], "rb") as f:
    binary_model = pickle.load(f)
with open(MULTICLASS_PATHS[model_choice], "rb") as f:
    multiclass_model = pickle.load(f)

# -------------------------
# Single Input Prediction
# -------------------------
st.subheader("🔹 Single Patient Prediction")

# Define feature names (from dataset)
feature_names = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]

inputs = {}
cols = st.columns(4)
for i, feature in enumerate(feature_names):
    with cols[i % 4]:
        val = st.text_input(feature, "0", key=f"feat_{i}")
        try:
            val = float(val)
        except:
            val = 0.0
        inputs[feature] = val

if st.button("Predict Heart Disease"):
    single_df = pd.DataFrame([inputs])
    single_scaled = scaler.transform(single_df)
    
    # Step 1: Binary prediction
    pred_bin = binary_model.predict(single_scaled)[0]
    if pred_bin == 0:
        st.success("✅ Prediction: **Healthy (No Heart Disease)**")
    else:
        st.error("⚠️ Prediction: **Heart Disease Detected**")
        
        # Step 2: Multiclass severity prediction
        pred_multi = multiclass_model.predict(single_scaled)[0]
        st.warning(f"Disease Severity Level: **{pred_multi}** (1=Low → 4=High)")

# -------------------------
# Batch Prediction
# -------------------------
st.subheader("📂 Batch Prediction via CSV")
uploaded_file = st.file_uploader("Upload CSV with features", type=["csv"])

if uploaded_file is not None:
    user_df = pd.read_csv(uploaded_file)
    st.write("### Uploaded Data Preview")
    st.dataframe(user_df.head())

    scaled = scaler.transform(user_df)

    preds_bin = binary_model.predict(scaled)
    preds_multi = multiclass_model.predict(scaled)

    user_df["Prediction"] = ["Healthy" if p == 0 else "Diseased" for p in preds_bin]
    user_df["Severity Level"] = [
        preds_multi[i] if preds_bin[i] == 1 else None for i in range(len(preds_bin))
    ]

    st.write("### Predictions")
    st.dataframe(user_df.head())

    csv = user_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download Predictions", data=csv, file_name="predictions.csv", mime="text/csv")

# -------------------------
# Footer
# -------------------------
st.markdown("---", unsafe_allow_html=True)

st.markdown(
    """
    <div style="text-align: center;">
        <p><strong>Created by: Samruddhi R. Panhalkar</strong></p>
        <p><strong>Roll No: USN- 2MM22RI014</strong></p>
        <p>📧 samruddhipanhalkar156@gmail.com | 📱 +91-8951831491</p>
        <p>🏫 Maratha Mandal Engineering College</p>
    </div>
    """,
    unsafe_allow_html=True,
)
