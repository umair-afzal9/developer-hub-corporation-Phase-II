import sys
import os
import argparse
import subprocess

# Ensure the 'src' directory is in python path
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from src.data_ingestion import load_and_split_data
from src.train import train_and_tune_models
from src.predict import predict_churn

def launch_dashboard():
    print("==========================================================")
    print("LAUNCHING STREAMLIT CHURN PREDICTION DASHBOARD")
    print("==========================================================\n")
    
    app_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'app.py')
    if not os.path.exists(app_path):
        print(f"Error: app.py not found at {app_path}")
        sys.exit(1)
        
    print(f"Starting Streamlit dashboard... (Ctrl+C to stop)")
    try:
        # Launch streamlit run app.py
        subprocess.run(["streamlit", "run", app_path], check=True)
    except KeyboardInterrupt:
        print("\nDashboard stopped by user.")
    except Exception as e:
        print(f"Error starting Streamlit dashboard: {e}")
        sys.exit(1)

def run_pipeline(test_predictions=True):
    print("==========================================================")
    print("STARTING END-TO-END CUSTOMER CHURN PREDICTION PIPELINE")
    print("==========================================================\n")
    
    # Step 1: Data Ingestion
    print("STEP 1: Ingesting Data...")
    X_train, X_test, y_train, y_test = load_and_split_data()
    print("Data ingestion completed successfully!\n")
    
    # Step 2: Training and Tuning
    print("STEP 2: Running Pipeline Training & Hyperparameter Tuning...")
    best_model_name, best_pipeline = train_and_tune_models()
    print("Training and hyperparameter tuning completed successfully!\n")
    
    if test_predictions:
        # Step 3: Run Inference Verification
        print("STEP 3: Testing Predictions with Sample Customer Data...")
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
                'TotalCharges': '29.85'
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
                'TotalCharges': ' '
            }
        ]
        
        predictions = predict_churn(sample_customers)
        for i, res in enumerate(predictions):
            print(f"\nCustomer {i+1} ({sample_customers[i]['customerID']}):")
            print(f"  Tenure: {sample_customers[i]['tenure']} months")
            print(f"  Monthly Charges: ${sample_customers[i]['MonthlyCharges']}")
            print(f"  Total Charges: '{sample_customers[i]['TotalCharges']}'")
            print(f"  Churn Prediction: {res['churn_prediction']}")
            print(f"  Churn Probability: {res['churn_probability']:.4%}")
            
        print("\n==========================================================")
        print("END-TO-END PIPELINE RUN COMPLETED SUCCESSFULLY!")
        print("==========================================================")
        print("\nTo launch the interactive Streamlit dashboard, run:")
        print("  python run.py --dashboard")

def main():
    parser = argparse.ArgumentParser(description="Customer Churn ML Pipeline Runner")
    parser.add_argument("--dashboard", action="store_true", help="Launch the Streamlit interactive dashboard")
    parser.add_argument("--train", action="store_true", help="Run dataset download and training only")
    args = parser.parse_args()
    
    if args.dashboard:
        launch_dashboard()
    elif args.train:
        run_pipeline(test_predictions=False)
    else:
        run_pipeline(test_predictions=True)

if __name__ == "__main__":
    main()
