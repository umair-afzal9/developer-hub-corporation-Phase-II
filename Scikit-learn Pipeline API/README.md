# Customer Churn Prediction ML Pipeline

A reusable, production-ready machine learning pipeline for predicting customer churn using the **Telco Churn Dataset** and the **Scikit-learn Pipeline API**.

## Project Architecture

This project is structured for easy setup, execution, and deployment inside **VS Code**. It uses a modular design to separate data downloading, custom preprocessing, model training/tuning, and inference.

```
├── data/                       # Cached datasets (created automatically)
│   └── Telco-Customer-Churn.csv
├── models/                     # Serialized pipelines and runs metadata
│   ├── best_churn_pipeline.joblib
│   └── model_summary.txt
├── src/                        # Python modules
│   ├── __init__.py
│   ├── data_ingestion.py       # Handles downloading & train-test split
│   ├── preprocessing.py        # Defines custom cleaning and ColumnTransformer
│   ├── train.py                # Hyperparameter tuning (GridSearchCV) and model evaluation
│   └── predict.py              # Loads exported model and performs inference
├── app.py                      # Streamlit interactive dashboard UI
├── requirements.txt            # Package dependencies
├── README.md                   # Setup and execution guide
└── run.py                      # Main pipeline runner (supports CLI args & dashboard launch)
```

---

## Technical Highlights

### 1. Robust Preprocessing Pipeline
Customer data in production often contains issues such as:
- **Identifier columns** (like `customerID`) that should not be used as features.
- **Data type mismatches** (e.g., `TotalCharges` is read as a string/object because of empty spaces `" "` representing new customers with `tenure = 0`).
- **Missing values** (NaNs).
- **Categorical columns** that need encoding.

We solved this by creating a custom Scikit-learn transformer: `ChurnFeatureSelectorAndCleaner` in `src/preprocessing.py`. It inherits from `BaseEstimator` and `TransformerMixin` to cleanly drop identifiers and convert `TotalCharges` into numeric values, coercing any whitespace to `NaN` *within the pipeline context*.

This is followed by a `ColumnTransformer` with two tracks:
- **Numerical Track**: Imputation of missing values via `SimpleImputer(strategy='median')` followed by scaling via `StandardScaler()`.
- **Categorical Track**: Imputation of missing values via `SimpleImputer(strategy='most_frequent')` followed by one-hot encoding via `OneHotEncoder(drop='first', handle_unknown='ignore')`.

### 2. Hyperparameter Tuning
We trained **Logistic Regression** and **Random Forest** models and performed a systematic hyperparameter search using `GridSearchCV`. Since customer churn is typically an imbalanced classification task, we optimized for the **F1-score** rather than accuracy to balance precision and recall.

---

## Getting Started in VS Code

### 1. Prerequisites
Ensure you have Python 3.8+ installed.

### 2. Install Dependencies
Open your VS Code terminal and run:
```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit Dashboard
You can start the interactive Streamlit dashboard directly using:
```bash
python run.py --dashboard
```
Alternatively, you can run it via Streamlit directly:
```bash
streamlit run app.py
```
This will open the dashboard in your web browser (typically at `http://localhost:8501`).

### 4. Run the End-to-End CLI Pipeline
To run the full CLI pipeline (download, train models, select best model, run sample inference check):
```bash
python run.py
```

### 5. Running Separate Steps
If you wish to run parts of the pipeline individually:
- **Data Ingestion only**:
  ```bash
  python src/data_ingestion.py
  ```
- **Training & Tuning only**:
  ```bash
  python src/train.py
  ```
- **Run Predictions on Custom Data**:
  ```bash
  python src/predict.py
  ```

---

## Model Evaluation Results

After running `GridSearchCV` over the hyperparameter spaces, the final metrics on the **Test Set** (20% holdout) are as follows:

| Metric | Logistic Regression (Selected Best) | Random Forest |
|---|---|---|
| **Accuracy** | **80.48%** | 79.70% |
| **Precision (Class 1)** | **65.52%** | 64.38% |
| **Recall (Class 1)** | **55.88%** | 52.67% |
| **F1-Score (Class 1)** | **60.32%** | 57.94% |
| **ROC-AUC** | **0.8412** | 0.8396 |

### Best Hyperparameters:
- **Logistic Regression**: `C = 10.0`, `solver = 'lbfgs'`
- **Random Forest**: `max_depth = 10`, `min_samples_split = 2`, `n_estimators = 50`

---

## Production Inference Example

The pipeline exports a complete `best_churn_pipeline.joblib` file. To perform inference on new customer payloads, import `predict_churn` from `src/predict.py`:

```python
from src.predict import predict_churn

new_customer = {
    'customerID': '9999-ABCD',
    'gender': 'Female',
    'SeniorCitizen': 0,
    'Partner': 'Yes',
    'Dependents': 'No',
    'tenure': 2,
    'PhoneService': 'Yes',
    'MultipleLines': 'No',
    'InternetService': 'Fiber optic',
    'OnlineSecurity': 'No',
    'OnlineBackup': 'No',
    'DeviceProtection': 'No',
    'TechSupport': 'No',
    'StreamingTV': 'No',
    'StreamingMovies': 'No',
    'Contract': 'Month-to-month',
    'PaperlessBilling': 'Yes',
    'PaymentMethod': 'Electronic check',
    'MonthlyCharges': 70.05,
    'TotalCharges': '140.10'
}

result = predict_churn(new_customer)
print(result)
# Output: [{'churn_prediction': 'Yes', 'churn_probability': 0.5921}]
```
