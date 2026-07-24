# 🏠 House Price Prediction System

An end-to-end machine learning application that predicts residential property prices based on
location, area, number of bedrooms, and other property attributes.

Built for the **AI & Machine Learning Internship — Task 1** (Kinetrexa Software Pvt. Ltd.).

---

## 📌 Overview

This project takes raw property listing data, cleans and preprocesses it, performs exploratory
data analysis, engineers useful features, trains and compares multiple regression models, and
serves the best model through both a command-line and a web (Streamlit) prediction interface.

## 🗂️ Project Structure

```
house-price-prediction/
├── data/
│   └── housing_data.csv              # Raw dataset (3,015 property records)
├── notebooks/
│   └── house_price_prediction.ipynb  # Full pipeline: EDA → modeling → evaluation
├── src/
│   ├── generate_data.py              # Synthetic dataset generator
│   ├── data_preprocessing.py         # Cleaning & feature engineering functions
│   ├── train_model.py                # Trains & compares models, saves the best one
│   └── predict.py                    # CLI prediction interface
├── app/
│   └── streamlit_app.py              # Web-based prediction interface
├── models/
│   ├── house_price_model.pkl         # Trained model (preprocessing + regressor)
│   └── metrics.json                  # Saved evaluation metrics
├── model_evaluation_report.md        # Detailed model comparison & metrics
├── requirements.txt
└── README.md
```

## ⚙️ Features

- **Data Cleaning & Preprocessing** — duplicate removal, missing-value imputation, outlier
  filtering.
- **Exploratory Data Analysis (EDA)** — distribution plots, correlation heatmap, price-vs-feature
  visualizations (see the notebook).
- **Feature Engineering** — derived features such as `floor_ratio`, `bath_bed_ratio`,
  `is_new_property`, `is_close_to_center`, `total_rooms`.
- **Regression Model Development** — Linear Regression, Ridge, Random Forest, Gradient Boosting,
  and XGBoost, compared with 5-fold cross-validation.
- **Model Performance Evaluation** — MAE, RMSE, R² on a held-out test set (see
  `model_evaluation_report.md`).
- **Prediction Interface** — a CLI tool (`src/predict.py`) and a Streamlit web app
  (`app/streamlit_app.py`) for interactive predictions.

## 📊 Dataset

The dataset (`data/housing_data.csv`, 3,015 rows) contains residential property listings across
six Indian cities with the following fields:

| Column | Description |
|---|---|
| `city` | City the property is located in |
| `locality_tier` | Premium / Mid-Range / Affordable |
| `property_type` | Apartment / Independent House / Villa |
| `area_sqft` | Built-up area (sqft) |
| `bedrooms`, `bathrooms`, `balconies` | Room counts |
| `floor_no`, `total_floors` | Floor position |
| `age_years` | Age of the property |
| `furnishing` | Unfurnished / Semi-Furnished / Furnished |
| `parking_spots` | Number of parking spots |
| `facing` | Direction the property faces |
| `distance_to_city_center_km` | Distance to city center |
| `price_lakhs` | **Target** — price in INR Lakhs |

> Note: the dataset is synthetically generated with realistic, feature-correlated pricing rules
> (see `src/generate_data.py`) so the full pipeline — including data cleaning of injected
> missing values and duplicates — can be demonstrated end-to-end.

## 🚀 Getting Started

### 1. Clone & install dependencies

```bash
git clone <your-repo-url>
cd house-price-prediction
pip install -r requirements.txt
```

### 2. Regenerate the dataset (optional — already included)

```bash
python src/generate_data.py
```

### 3. Train the model

```bash
python src/train_model.py
```

This trains and compares 5 regression models, saves the best pipeline to
`models/house_price_model.pkl`, and writes `model_evaluation_report.md`.

### 4. Explore the notebook

```bash
jupyter notebook notebooks/house_price_prediction.ipynb
```

### 5. Run the prediction interface

**CLI:**
```bash
python src/predict.py --city Bengaluru --locality_tier Premium --property_type Apartment \
  --area_sqft 1450 --bedrooms 3 --bathrooms 2 --balconies 2 --floor_no 5 --total_floors 12 \
  --age_years 4 --furnishing Semi-Furnished --parking_spots 1 --facing North \
  --distance_to_city_center_km 6.5
```

Or run `python src/predict.py` with no arguments for an interactive prompt.

**Web app (Streamlit):**
```bash
streamlit run app/streamlit_app.py
```

## 🧠 Model Performance

The best model (selected automatically by test-set R²) achieves:

| Metric | Value |
|---|---|
| R² (Test) | ~0.81 |
| MAE | ~5.1 Lakhs |
| RMSE | ~6.9 Lakhs |

Full comparison across all models is in [`model_evaluation_report.md`](./model_evaluation_report.md).

## 🛠️ Tech Stack

- **Python 3.12**
- **pandas / numpy** — data manipulation
- **matplotlib / seaborn** — visualization
- **scikit-learn** — preprocessing pipelines & regression models
- **XGBoost** — gradient-boosted regression
- **joblib** — model persistence
- **Streamlit** — prediction web interface

## 📄 License

This project was built as part of an internship task assignment and is provided for educational
and portfolio purposes.

## 👤 Author

**Manu K**
AI & Machine Learning Intern — Kinetrexa Software Pvt. Ltd.
