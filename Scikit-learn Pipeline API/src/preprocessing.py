import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

class ChurnFeatureSelectorAndCleaner(BaseEstimator, TransformerMixin):
    """
    Custom transformer to clean the dataset before passing to ColumnTransformer.
    - Drops 'customerID' if present.
    - Converts 'TotalCharges' to numeric and forces empty/whitespace strings to NaN.
    """
    def __init__(self):
        pass
        
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        # Create a copy to prevent side-effects on original data
        X = X.copy()
        
        # Drop customerID if it exists in the columns
        if 'customerID' in X.columns:
            X = X.drop(columns=['customerID'])
            
        # Convert TotalCharges to numeric, coercing spaces or invalid strings to NaN
        if 'TotalCharges' in X.columns:
            X['TotalCharges'] = pd.to_numeric(X['TotalCharges'], errors='coerce')
            
        # Convert SeniorCitizen to string category so it is handled by the categorical pipeline
        if 'SeniorCitizen' in X.columns:
            X['SeniorCitizen'] = X['SeniorCitizen'].astype(str)
            
        return X

def build_preprocessor():
    """
    Constructs the ColumnTransformer for the Telco Churn dataset.
    Defines distinct pipelines for numerical and categorical features.
    """
    # Define features based on their type
    numeric_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
    
    categorical_features = [
        'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'PhoneService', 
        'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 
        'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 
        'Contract', 'PaperlessBilling', 'PaymentMethod'
    ]

    # Numeric Pipeline: Median Imputer + Standard Scaling
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Categorical Pipeline: Most Frequent Imputer + One-Hot Encoding
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False))
    ])

    # ColumnTransformer combining numeric and categorical transformations
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='drop' # Drops any columns not explicitly mentioned (like customerID if not dropped yet)
    )
    
    return preprocessor

def build_full_preprocessing_pipeline():
    """
    Builds the full preprocessing pipeline including the custom cleaner.
    """
    return Pipeline(steps=[
        ('cleaner', ChurnFeatureSelectorAndCleaner()),
        ('preprocessor', build_preprocessor())
    ])

if __name__ == "__main__":
    # Quick test of preprocessing pipeline
    from data_ingestion import load_and_split_data
    
    X_train, X_test, y_train, y_test = load_and_split_data()
    pipeline = build_full_preprocessing_pipeline()
    
    X_train_processed = pipeline.fit_transform(X_train)
    print(f"Original shape: {X_train.shape}")
    print(f"Processed shape: {X_train_processed.shape}")
    print("Preprocessing pipeline built and tested successfully!")
