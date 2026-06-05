import os
import joblib
import pandas as pd
import json

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "best_churn_pipeline.joblib")

def load_pipeline():
    """Load the trained machine learning pipeline."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Trained pipeline model not found at {MODEL_PATH}. "
            "Please run train.py first to train and export the pipeline."
        )
    return joblib.load(MODEL_PATH)

def predict_churn(customer_data):
    """
    Predict churn for given customer data.
    
    Parameters:
    customer_data (dict, list of dicts, or pd.DataFrame): The raw customer data to predict on.
    
    Returns:
    list of dicts: Prediction results containing predicted class (Yes/No) and churn probability.
    """
    pipeline = load_pipeline()
    
    # Convert input to DataFrame
    if isinstance(customer_data, dict):
        df = pd.DataFrame([customer_data])
    elif isinstance(customer_data, list):
        df = pd.DataFrame(customer_data)
    elif isinstance(customer_data, pd.DataFrame):
        df = customer_data.copy()
    else:
        raise TypeError("Input customer_data must be a dictionary, list of dictionaries, or pandas DataFrame.")
        
    # Make predictions
    predictions = pipeline.predict(df)
    probabilities = pipeline.predict_proba(df)[:, 1]
    
    # Format response
    results = []
    for pred, prob in zip(predictions, probabilities):
        results.append({
            'churn_prediction': 'Yes' if pred == 1 else 'No',
            'churn_probability': round(float(prob), 4)
        })
        
    return results

if __name__ == "__main__":
    # Example usage / test run with sample data
    # Notice we include 'customerID' and let it be string-based to test the preprocessing pipeline
    sample_customers = [
        {
            'customerID': '7590-VHVEG',
            'gender': 'Female',
            'SeniorCitizen': 0,
            'Partner': 'Yes',
            'Dependents': 'No',
            'tenure': 1,
            'PhoneService': 'No',
            'MultipleLines': 'No phone service',
            'InternetService': 'DSL',
            'OnlineSecurity': 'No',
            'OnlineBackup': 'Yes',
            'DeviceProtection': 'No',
            'TechSupport': 'No',
            'StreamingTV': 'No',
            'StreamingMovies': 'No',
            'Contract': 'Month-to-month',
            'PaperlessBilling': 'Yes',
            'PaymentMethod': 'Electronic check',
            'MonthlyCharges': 29.85,
            'TotalCharges': '29.85'  # passed as string to test conversion
        },
        {
            'customerID': '5575-GNVDE',
            'gender': 'Male',
            'SeniorCitizen': 0,
            'Partner': 'No',
            'Dependents': 'No',
            'tenure': 34,
            'PhoneService': 'Yes',
            'MultipleLines': 'No',
            'InternetService': 'DSL',
            'OnlineSecurity': 'Yes',
            'OnlineBackup': 'No',
            'DeviceProtection': 'Yes',
            'TechSupport': 'No',
            'StreamingTV': 'No',
            'StreamingMovies': 'No',
            'Contract': 'One year',
            'PaperlessBilling': 'No',
            'PaymentMethod': 'Mailed check',
            'MonthlyCharges': 56.95,
            'TotalCharges': '1889.5'  # numeric as string
        },
        {
            'customerID': '1234-NEWCU',
            'gender': 'Female',
            'SeniorCitizen': 1,
            'Partner': 'No',
            'Dependents': 'No',
            'tenure': 0,
            'PhoneService': 'Yes',
            'MultipleLines': 'Yes',
            'InternetService': 'Fiber optic',
            'OnlineSecurity': 'No',
            'OnlineBackup': 'No',
            'DeviceProtection': 'No',
            'TechSupport': 'No',
            'StreamingTV': 'Yes',
            'StreamingMovies': 'Yes',
            'Contract': 'Month-to-month',
            'PaperlessBilling': 'Yes',
            'PaymentMethod': 'Electronic check',
            'MonthlyCharges': 90.0,
            'TotalCharges': ' '  # space representation of missing value for new customer
        }
    ]
    
    print("Testing predictions with sample customer data...")
    try:
        results = predict_churn(sample_customers)
        print(json.dumps(results, indent=2))
    except Exception as e:
        print(f"\nCould not run predictions. Error: {e}")
        print("Hint: This is expected if you haven't run the training pipeline yet. Run src/train.py first.")
