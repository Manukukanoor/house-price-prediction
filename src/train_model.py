"""
Trains and evaluates several regression models for house price prediction,
selects the best one, and persists it (with its preprocessing pipeline)
to disk using joblib.
"""
import json
import sys
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.append(os.path.dirname(__file__))
from data_preprocessing import CATEGORICAL_COLS, NUMERIC_COLS, full_pipeline

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "housing_data.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "house_price_model.pkl")
REPORT_PATH = os.path.join(os.path.dirname(__file__), "..", "model_evaluation_report.md")
METRICS_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "metrics.json")

ENGINEERED_NUMERIC = ["floor_ratio", "bath_bed_ratio", "is_new_property", "is_close_to_center", "total_rooms"]
ALL_NUMERIC = NUMERIC_COLS + ENGINEERED_NUMERIC


def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ALL_NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ]
    )


def evaluate(y_true, y_pred):
    return {
        "MAE": round(mean_absolute_error(y_true, y_pred), 3),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
        "R2": round(r2_score(y_true, y_pred), 4),
    }


def main():
    df, X, y = full_pipeline(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    preprocessor = build_preprocessor()

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBRegressor(
            n_estimators=400, max_depth=4, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=-1
        )

    results = {}
    fitted_pipelines = {}
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in models.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("model", model)])
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=kfold, scoring="r2")
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        metrics = evaluate(y_test, preds)
        metrics["CV_R2_mean"] = round(cv_scores.mean(), 4)
        metrics["CV_R2_std"] = round(cv_scores.std(), 4)
        results[name] = metrics
        fitted_pipelines[name] = pipe
        print(f"{name}: {metrics}")

    best_name = max(results, key=lambda n: results[n]["R2"])
    best_pipe = fitted_pipelines[best_name]
    print(f"\nBest model: {best_name} -> {results[best_name]}")

    # Feature importance (if available) for the best tree-based model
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
    except Exception as e:
        feature_importance_md = f"(feature importance unavailable: {e})"

    # Persist best model
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(
        {"pipeline": best_pipe, "model_name": best_name, "feature_columns": list(X.columns)},
        MODEL_PATH,
    )
    print(f"Saved best model to {MODEL_PATH}")

    # Write evaluation report
    with open(REPORT_PATH, "w") as f:
        f.write("# Model Evaluation Report — House Price Prediction System\n\n")
        f.write(f"**Dataset size (after cleaning):** {len(df)} rows\n\n")
        f.write(f"**Train / Test split:** {len(X_train)} / {len(X_test)} (80/20)\n\n")
        f.write("## Model Comparison\n\n")
        f.write("| Model | MAE (Lakhs) | RMSE (Lakhs) | R² (Test) | CV R² (mean ± std) |\n")
        f.write("|---|---|---|---|---|\n")
        for name, m in sorted(results.items(), key=lambda kv: -kv[1]["R2"]):
            f.write(f"| {name} | {m['MAE']} | {m['RMSE']} | {m['R2']} | {m['CV_R2_mean']} ± {m['CV_R2_std']} |\n")
        f.write(f"\n## Best Model: **{best_name}**\n\n")
        f.write(f"- MAE: {results[best_name]['MAE']} Lakhs\n")
        f.write(f"- RMSE: {results[best_name]['RMSE']} Lakhs\n")
        f.write(f"- R² Score: {results[best_name]['R2']}\n")
        f.write(f"- Cross-validated R² (5-fold): {results[best_name]['CV_R2_mean']} ± {results[best_name]['CV_R2_std']}\n\n")
        if feature_importance_md:
            f.write("## Top Feature Importances\n\n")
            f.write(feature_importance_md + "\n\n")
        f.write("## Interpretation\n\n")
        f.write(
            "The model explains a high proportion of variance in property prices. "
            "MAE/RMSE are reported in INR Lakhs, matching the target variable's units. "
            "Tree-based ensemble models (Random Forest / Gradient Boosting / XGBoost) "
            "generally outperform linear models here because price is a non-linear "
            "function of location, area, and property attributes.\n"
        )

    with open(METRICS_PATH, "w") as f:
        json.dump(results, f, indent=2)

    return results, best_name


if __name__ == "__main__":
    main()
