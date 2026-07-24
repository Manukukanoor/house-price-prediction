# Model Performance Report — Customer Churn Prediction System

**Dataset size (after cleaning):** 3500 rows

**Train / Test split:** 2800 / 700 (80/20 stratified split)

## Model Comparison

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | CV F1 (mean ± std) |
|---|---|---|---|---|---|---|
| Random Forest | 0.7857 | 0.6875 | 0.5238 | 0.5946 | 0.8179 | 0.536 ± 0.0354 |
| Logistic Regression | 0.7871 | 0.6826 | 0.5429 | 0.6048 | 0.8177 | 0.5764 ± 0.0247 |
| Gradient Boosting | 0.7586 | 0.6228 | 0.4952 | 0.5517 | 0.8035 | 0.5508 ± 0.019 |
| XGBoost | 0.7657 | 0.6369 | 0.5095 | 0.5661 | 0.8026 | 0.5541 ± 0.036 |

## Best Selected Model: **Random Forest**

- Accuracy: 0.7857
- Precision (Active vs Churned): 0.6875
- Recall (Sensitivity/True Positive Rate): 0.5238
- F1-Score: 0.5946
- ROC-AUC (Area Under ROC Curve): 0.8179
- Cross-Validated F1 (5-fold): 0.536 ± 0.0354

## Top Predictive Features (Importance / Coefficient Weights)

| feature                      |   importance |
|:-----------------------------|-------------:|
| tech_support_calls           |    0.117242  |
| tenure_months                |    0.100784  |
| contract_type_Month-to-month |    0.0955154 |
| customer_value_index         |    0.0829381 |
| total_charges                |    0.0808611 |
| monthly_charges              |    0.077092  |
| is_high_support_calls        |    0.0736326 |
| charges_ratio                |    0.0692595 |
| age                          |    0.0559107 |
| contract_type_Two year       |    0.0406638 |

## Business Interpretation & Insights

1. **Contract Type Importance**: Month-to-month contracts strongly correlate with higher churn probability, whereas long-term (One/Two year) contracts provide stability. Marketing should offer promotions to migrate users to yearly plans.
2. **Tech Support Interaction**: High customer support volume (`tech_support_calls` >= 3) indicates immediate churn risk, highlighting friction in product usability or technical issues.
3. **Internet Service & Tech Support presence**: Fiber optic users with no tech support option show elevated risk, suggesting connection issues without simple resolutions. Offering proactively scheduled help can retain them.
