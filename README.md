# Customer Churn Prediction Using Machine Learning
Educational end-to-end classification project using Python, pandas, scikit-learn and Streamlit.

## Dataset
By default, train.py generates 2,000 synthetic customer records with a fixed random seed. These are not real customer data and results do not establish real-world performance. Optionally supply data/customers.csv with tenure, MonthlyCharges, TotalCharges, Contract, InternetService and Churn (Yes/No). Use only data you have permission to publish. The app approximates total charges as tenure times monthly charges.

## Setup
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python -m streamlit run app.py
```
## Workflow
Clean data, visualize churn and tenure, split into training/validation/test sets, preprocess numeric and categorical features, compare Logistic Regression and Random Forest on validation ROC-AUC, refit the selected model and evaluate on held-out test data.

## Outputs
outputs/validation_metrics.csv, test_metrics.csv, churn_distribution.png, tenure_by_churn.png, confusion_matrix.png and model.joblib. Only load model files you trust.

## Limitations
Synthetic data, limited features, no external validation or probability calibration. This is a learning project, not a production system. Report actual results from your own run.
