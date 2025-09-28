import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from datetime import datetime as dt
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# =====================
# Folder Setup (Use existing folders)
# =====================
EDA_DIR = "EDA Results"
MODELS_DIR = "Models"
RESULTS_DIR = "Model Results"

# =====================
# Load Dataset (UCI Heart Disease)
# =====================
print("Loading Dataset (UCI Heart Disease)..........")
from ucimlrepo import fetch_ucirepo
heart_disease = fetch_ucirepo(id=45)
X = heart_disease.data.features
y = heart_disease.data.targets

# Fix missing values
X[["thal","ca"]] = X[["thal","ca"]].apply(lambda x: x.fillna(x.mode()[0]), axis=1)

# =====================
# EDA
# =====================
print('Sarting EDA.........')
plt.figure(figsize=(15,10))
plt.title("Box Plots for Outliers")
X.boxplot()
plt.xticks(rotation=90)
plt.savefig(os.path.join(EDA_DIR, f"boxplot_{dt.now().strftime('%y_%b_%d_%H_%M')}.jpg"))
plt.close()

plt.figure(figsize=(10,10))
sns.heatmap(X.corr(), annot=True, cmap='Blues')
plt.savefig(os.path.join(EDA_DIR, f"heatmap_{dt.now().strftime('%y_%b_%d_%H_%M')}.jpg"))
plt.close()

# =====================
# Feature Scaling
# =====================
print('Sarting Scaling..........')
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

with open(os.path.join(MODELS_DIR, "scaler.pkl"), "wb") as f:
    pickle.dump(scaler, f)

# =====================
# Binary & Multiclass Target
# =====================
y_binary = y.copy()
y_binary[y_binary > 0] = 1

# =====================
# Train-Test Split
# =====================
X_train_bin, X_test_bin, y_train_bin, y_test_bin = train_test_split(X_scaled, y_binary, test_size=0.2, random_state=42, stratify=y_binary)
X_train_multi, X_test_multi, y_train_multi, y_test_multi = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

# =====================
# Models & Expanded Hyperparameters
# =====================
print('Model Training Started.....')
models = {
    "LogisticRegression": (
        LogisticRegression(max_iter=1000),
        {"C": [0.01, 0.1, 1, 5, 10, 50], "solver": ["newton-cg", "lbfgs", "saga"], "multi_class": ["ovr", "multinomial"]}
    ),
    "SVM": (
        SVC(probability=True),
        {"C": [0.01, 0.1, 1, 10, 50], "kernel": ["linear", "rbf", "poly", "sigmoid"], "gamma": ["scale", "auto"]}
    ),
    "RandomForest": (
        RandomForestClassifier(),
        {"n_estimators": [100, 200, 500], "max_depth": [3, 5, 10, None], "min_samples_split": [2, 5, 10], "min_samples_leaf": [1, 2, 4], "max_features": ["sqrt", "log2", None]}
    ),
    "XGBoost": (
        XGBClassifier(eval_metric='mlogloss', use_label_encoder=False),
        {"n_estimators": [100, 200, 500], "max_depth": [3, 5, 7, 10], "learning_rate": [0.01, 0.05, 0.1, 0.2], "subsample": [0.6, 0.8, 1.0], "colsample_bytree": [0.6, 0.8, 1.0]}
    )
}

results = []

# =====================
# Training Function
# =====================
def train_and_evaluate(X_train, X_test, y_train, y_test, task_type="binary"):
    for name, (model, params) in models.items():
        grid = GridSearchCV(model, params, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42), scoring="accuracy", n_jobs=-1)
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_

        filename = f"{name}_{task_type}.pkl"
        with open(os.path.join(MODELS_DIR, filename), "wb") as f:
            pickle.dump(best_model, f)

        y_train_pred = best_model.predict(X_train)
        y_test_pred = best_model.predict(X_test)

        if task_type == "binary":
            y_train_prob = best_model.predict_proba(X_train)[:,1]
            y_test_prob = best_model.predict_proba(X_test)[:,1]
            auc_train = roc_auc_score(y_train, y_train_prob)
            auc_test = roc_auc_score(y_test, y_test_prob)
        else:
            auc_train, auc_test = np.nan, np.nan

        for split, y_true, y_pred, auc in [
            ("Train", y_train, y_train_pred, auc_train),
            ("Test", y_test, y_test_pred, auc_test)
        ]:
            results.append({
                "Model": name,
                "Task": task_type,
                "Split": split,
                "Accuracy": accuracy_score(y_true, y_pred),
                "Precision_weighted": precision_score(y_true, y_pred, average="weighted"),
                "Recall_weighted": recall_score(y_true, y_pred, average="weighted"),
                "F1_weighted": f1_score(y_true, y_pred, average="weighted"),
                "Precision_macro": precision_score(y_true, y_pred, average="macro"),
                "Recall_macro": recall_score(y_true, y_pred, average="macro"),
                "F1_macro": f1_score(y_true, y_pred, average="macro"),
                "AUC ROC": auc
            })

# =====================
# Train for Binary (Healthy vs Diseased)
# =====================
train_and_evaluate(X_train_bin, X_test_bin, y_train_bin, y_test_bin, task_type="binary")

# =====================
# Train for Multiclass (0–4 severity levels)
# =====================
train_and_evaluate(X_train_multi, X_test_multi, y_train_multi, y_test_multi, task_type="multiclass")

# =====================
# Save Results
# =====================
results_df = pd.DataFrame(results)
results_file = os.path.join(RESULTS_DIR, f"model_results_{dt.now().strftime('%y_%b_%d_%H_%M')}.xlsx")
results_df.to_excel(results_file, index=False)

print("✅ Pipeline completed! All models and results are saved.")