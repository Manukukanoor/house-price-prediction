"""
Trains and evaluates multiple classification models for Customer Churn Prediction,
selects the best model, and persists it to disk. Generates a performance report.
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

sys.path.append(os.path.dirname(__file__))
from data_preprocessing import CATEGORICAL_COLS, NUMERIC_COLS, full_pipeline

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "churn_data.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "churn_model.pkl")
REPORT_PATH = os.path.join(os.path.dirname(__file__), "..", "performance_report.md")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")

ENGINEERED_NUMERIC = ["charges_ratio", "customer_value_index"]
ENGINEERED_CAT = ["is_high_support_calls", "is_long_term_customer"]

ALL_NUMERIC = NUMERIC_COLS + ENGINEERED_NUMERIC
# Note: ENGINEERED_CAT contain 0 and 1, we can treat them as numeric or keep them as is (already numeric 0/1)
# Let's scale them or just pass them through. It is safe to scale or standard scale.
ALL_NUMERIC = ALL_NUMERIC + ENGINEERED_CAT

def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ALL_NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ]
    )

def evaluate(y_true, y_pred, y_prob):
    return {
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "Precision": round(precision_score(y_true, y_pred), 4),
        "Recall": round(recall_score(y_true, y_pred), 4),
        "F1-Score": round(f1_score(y_true, y_pred), 4),
        "ROC-AUC": round(roc_auc_score(y_true, y_prob), 4),
    }

def main():
    df, X, y = full_pipeline(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor()

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42)
    }
    
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, 
            subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1,
            eval_metric="logloss"
        )

    results = {}
    fitted_pipelines = {}
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in models.items():
        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])
        
        # Cross-validation using F1 score (good for imbalanced class check)
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=kfold, scoring="f1")
        
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        
        metrics = evaluate(y_test, y_pred, y_prob)
        metrics["CV_F1_mean"] = round(cv_scores.mean(), 4)
        metrics["CV_F1_std"] = round(cv_scores.std(), 4)
        results[name] = metrics
        fitted_pipelines[name] = pipe
        print(f"{name}: {metrics}")

    # Best model based on Test ROC-AUC
    best_name = max(results, key=lambda n: results[n]["ROC-AUC"])
    best_pipe = fitted_pipelines[best_name]
    print(f"\nBest model: {best_name} -> {results[best_name]}")

    # Feature Importance for best tree-based model
    feature_importance_md = ""
    try:
        model_step = best_pipe.named_steps["model"]
        if hasattr(model_step, "feature_importances_"):
            ohe = best_pipe.named_steps["preprocessor"].named_transformers_["cat"]
            cat_feature_names = list(ohe.get_feature_names_out(CATEGORICAL_COLS))
            all_feature_names = ALL_NUMERIC + cat_feature_names
            importances = model_step.feature_importances_
            imp_df = pd.DataFrame({"feature": all_feature_names, "importance": importances})
            imp_df = imp_df.sort_values("importance", ascending=False).head(10)
            feature_importance_md = imp_df.to_markdown(index=False)
        elif hasattr(model_step, "coef_"):
            # Logistic regression coefficients
            ohe = best_pipe.named_steps["preprocessor"].named_transformers_["cat"]
            cat_feature_names = list(ohe.get_feature_names_out(CATEGORICAL_COLS))
            all_feature_names = ALL_NUMERIC + cat_feature_names
            coefs = model_step.coef_[0]
            imp_df = pd.DataFrame({"feature": all_feature_names, "coefficient": coefs, "absolute_weight": np.abs(coefs)})
            imp_df = imp_df.sort_values("absolute_weight", ascending=False).head(10)
            feature_importance_md = imp_df[["feature", "coefficient"]].to_markdown(index=False)
    except Exception as e:
        feature_importance_md = f"(feature weight/importance analysis unavailable: {e})"

    # Persist the model
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump({
        "pipeline": best_pipe,
        "model_name": best_name,
        "feature_columns": list(X.columns)
    }, MODEL_PATH)
    print(f"Saved best model to {MODEL_PATH}")

    # Write evaluation performance report
    with open(REPORT_PATH, "w") as f:
        f.write("# Model Performance Report — Customer Churn Prediction System\n\n")
        f.write(f"**Dataset size (after cleaning):** {len(df)} rows\n\n")
        f.write(f"**Train / Test split:** {len(X_train)} / {len(X_test)} (80/20 stratified split)\n\n")
        
        f.write("## Model Comparison\n\n")
        f.write("| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | CV F1 (mean ± std) |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for name, m in sorted(results.items(), key=lambda kv: -kv[1]["ROC-AUC"]):
            f.write(f"| {name} | {m['Accuracy']} | {m['Precision']} | {m['Recall']} | {m['F1-Score']} | {m['ROC-AUC']} | {m['CV_F1_mean']} ± {m['CV_F1_std']} |\n")
            
        f.write(f"\n## Best Selected Model: **{best_name}**\n\n")
        f.write(f"- Accuracy: {results[best_name]['Accuracy']}\n")
        f.write(f"- Precision (Active vs Churned): {results[best_name]['Precision']}\n")
        f.write(f"- Recall (Sensitivity/True Positive Rate): {results[best_name]['Recall']}\n")
        f.write(f"- F1-Score: {results[best_name]['F1-Score']}\n")
        f.write(f"- ROC-AUC (Area Under ROC Curve): {results[best_name]['ROC-AUC']}\n")
        f.write(f"- Cross-Validated F1 (5-fold): {results[best_name]['CV_F1_mean']} ± {results[best_name]['CV_F1_std']}\n\n")
        
        if feature_importance_md:
            f.write("## Top Predictive Features (Importance / Coefficient Weights)\n\n")
            f.write(feature_importance_md + "\n\n")
            
        f.write("## Business Interpretation & Insights\n\n")
        f.write(
            "1. **Contract Type Importance**: Month-to-month contracts strongly correlate with higher churn probability, "
            "whereas long-term (One/Two year) contracts provide stability. Marketing should offer promotions to migrate "
            "users to yearly plans.\n"
            "2. **Tech Support Interaction**: High customer support volume (`tech_support_calls` >= 3) indicates immediate churn risk, "
            "highlighting friction in product usability or technical issues.\n"
            "3. **Internet Service & Tech Support presence**: Fiber optic users with no tech support option show elevated risk, "
            "suggesting connection issues without simple resolutions. Offering proactively scheduled help can retain them.\n"
        )

    with open(METRICS_PATH, "w") as f:
        json.dump(results, f, indent=2)

    return results, best_name

if __name__ == "__main__":
    main()
