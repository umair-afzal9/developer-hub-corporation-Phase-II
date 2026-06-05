import os
import urllib.request
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
# Get the project root directory (one level up from src)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
DATA_PATH = os.path.join(DATA_DIR, "Telco-Customer-Churn.csv")

def download_dataset():
    """Download the Telco Customer Churn dataset from IBM GitHub repo if not already cached."""
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        print(f"Created directory: {DATA_DIR}")
        
    if not os.path.exists(DATA_PATH):
        print(f"Downloading dataset from {DATA_URL}...")
        try:
            # Set a User-Agent header to avoid potential blocks
            req = urllib.request.Request(
                DATA_URL, 
                headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
            )
            with urllib.request.urlopen(req) as response, open(DATA_PATH, 'wb') as out_file:
                out_file.write(response.read())
            print(f"Dataset successfully downloaded and saved to {DATA_PATH}")
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            raise e
    else:
        print(f"Dataset already cached at {DATA_PATH}")

def load_and_split_data(test_size=0.2, random_state=42):
    """
    Load the cached dataset, convert the target 'Churn' to binary integer,
    and return train-test splits.
    """
    download_dataset()
    
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    
    if 'Churn' not in df.columns:
        raise ValueError("Target column 'Churn' not found in dataset.")
        
    # Convert target Churn to binary (1 for Yes, 0 for No)
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    
    # We drop Churn for features X, keep the rest (including customerID, which we'll drop in pipeline)
    X = df.drop(columns=['Churn'])
    y = df['Churn']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"Train set: {X_train.shape[0]} rows, Test set: {X_test.shape[0]} rows")
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split_data()
    print("Data Ingestion module tested successfully.")
