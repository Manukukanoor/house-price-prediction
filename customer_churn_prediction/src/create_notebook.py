"""
Helper script to generate and execute the Jupyter Notebook for Task 2.
"""
import os
import json
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

notebook_path = os.path.join(os.path.dirname(__file__), "..", "notebooks", "customer_churn_prediction.ipynb")
os.makedirs(os.path.dirname(notebook_path), exist_ok=True)

nb = nbformat.v4.new_notebook()

# Define cells
cells = []

# Title
cells.append(nbformat.v4.new_markdown_cell("""# 📊 Customer Churn Prediction System

This notebook demonstrates the complete end-to-end Machine Learning pipeline for predicting customer churn.

### Steps:
1. **Exploratory Data Analysis (EDA)** — Understanding distributions and correlations.
2. **Data Cleaning** — Handling missing values and duplicates.
3. **Feature Engineering** — Deriving high-value predictors.
4. **Model Development** — Training and comparing classification algorithms.
5. **Model Evaluation** — Scoring models using ROC-AUC, F1-Score, and Accuracy.
"""))

# Imports
cells.append(nbformat.v4.new_code_cell("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

# Set plotting style
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)
"""))

# Load Data
cells.append(nbformat.v4.new_code_cell("""data_path = os.path.join("..", "data", "churn_data.csv")
df = pd.read_csv(data_path)
print(f"Dataset shape: {df.shape}")
df.head()
"""))

# Info & Missing Values
cells.append(nbformat.v4.new_code_cell("""print("Missing values per column:")
print(df.isna().sum())
"""))

# EDA Churn Distribution
cells.append(nbformat.v4.new_code_cell("""# Churn distribution
churn_counts = df["churn"].value_counts(normalize=True) * 100
sns.barplot(x=churn_counts.index, y=churn_counts.values)
plt.title("Customer Churn Distribution (%)")
plt.xlabel("Churned (1 = Yes, 0 = No)")
plt.ylabel("Percentage")
plt.show()
"""))

# EDA Contract Type vs Churn
cells.append(nbformat.v4.new_code_cell("""# Contract Type vs Churn
sns.countplot(data=df, x="contract_type", hue="churn")
plt.title("Churn Rate by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")
plt.show()
"""))

# EDA Tech Support Calls vs Churn
cells.append(nbformat.v4.new_code_cell("""# Tech Support Calls vs Churn
sns.boxplot(data=df, x="churn", y="tech_support_calls")
plt.title("Tech Support Calls vs Churn")
plt.xlabel("Churned")
plt.ylabel("Tech Support Calls")
plt.show()
"""))

# Data Cleaning
cells.append(nbformat.v4.new_markdown_cell("## 🧹 2. Data Cleaning & Preprocessing"))
cells.append(nbformat.v4.new_code_cell("""# Remove duplicates
before = len(df)
df = df.drop_duplicates()
print(f"Removed {before - len(df)} duplicate rows")

# Impute online_security with mode
mode_val = df["online_security"].mode()[0]
df["online_security"] = df["online_security"].fillna(mode_val)

# Impute total_charges with tenure * monthly_charges
impute_vals = df["monthly_charges"] * df["tenure_months"]
df["total_charges"] = df["total_charges"].fillna(impute_vals)

print("Missing values after cleaning:")
print(df.isna().sum())
"""))

# Feature Engineering
cells.append(nbformat.v4.new_markdown_cell("## ⚙️ 3. Feature Engineering"))
cells.append(nbformat.v4.new_code_cell("""# Create ratios and indices
df["charges_ratio"] = df["total_charges"] / (df["tenure_months"] * df["monthly_charges"]).replace(0, 1)
df["is_high_support_calls"] = (df["tech_support_calls"] >= 3).astype(int)
df["is_long_term_customer"] = (df["tenure_months"] >= 24).astype(int)
df["customer_value_index"] = (df["tenure_months"] * df["monthly_charges"]) / (df["age"]).replace(0, 1)

df.head()
"""))

# Modeling Setup
cells.append(nbformat.v4.new_markdown_cell("## 🧠 4. Model Training & Comparison"))
cells.append(nbformat.v4.new_code_cell("""from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

CATEGORICAL_COLS = ["gender", "contract_type", "internet_service", "tech_support", "online_security", "paperless_billing", "payment_method"]
NUMERIC_COLS = ["age", "tenure_months", "monthly_charges", "total_charges", "tech_support_calls"]
ENGINEERED_NUMERIC = ["charges_ratio", "customer_value_index"]
ENGINEERED_CAT = ["is_high_support_calls", "is_long_term_customer"]

ALL_NUMERIC = NUMERIC_COLS + ENGINEERED_NUMERIC + ENGINEERED_CAT

X = df[ALL_NUMERIC + CATEGORICAL_COLS]
y = df["churn"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), ALL_NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
    ]
)
"""))

# Train & Evaluate Models
cells.append(nbformat.v4.new_code_cell("""models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42)
}

results = {}
for name, model in models.items():
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])
    
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="f1")
    pipe.fit(X_train, y_train)
    
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    
    results[name] = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "CV F1 (Mean)": cv_scores.mean()
    }

results_df = pd.DataFrame(results).T
results_df
"""))

# Plot ROC Curves
cells.append(nbformat.v4.new_code_cell("""from sklearn.metrics import roc_curve

for name, model in models.items():
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])
    pipe.fit(X_train, y_train)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {results[name]['ROC-AUC']:.3f})")

plt.plot([0, 1], [0, 1], "k--", label="Random Guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves Comparison")
plt.legend()
plt.show()
"""))

nb.cells = cells

# Save
with open(notebook_path, "w", encoding="utf-8") as f:
    nbformat.write(nb, f)

print(f"Created notebook outline at {notebook_path}")

# Execute
print("Executing notebook to populate cell outputs...")
ep = ExecutePreprocessor(timeout=600, kernel_name="python3")
try:
    with open(notebook_path, "r", encoding="utf-8") as f:
        nb_to_exec = nbformat.read(f, as_version=4)
    # Execute relative to notebooks directory
    ep.preprocess(nb_to_exec, {"metadata": {"path": os.path.dirname(notebook_path)}})
    with open(notebook_path, "w", encoding="utf-8") as f:
        nbformat.write(nb_to_exec, f)
    print("Notebook executed and updated successfully.")
except Exception as e:
    print(f"Execution failed: {e}")
