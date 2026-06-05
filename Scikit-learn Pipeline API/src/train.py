import os
import joblib
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, classification_report, confusion_matrix
)

# Relative imports when executed from project root, or standard import when run directly
try:
    from src.data_ingestion import load_and_split_data
    from src.preprocessing import ChurnFeatureSelectorAndCleaner, build_preprocessor
except ImportError:
    from data_ingestion import load_and_split_data
    from preprocessing import ChurnFeatureSelectorAndCleaner, build_preprocessor

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

def train_and_tune_models():
    # 1. Load data
    print("Loading and splitting data...")
    X_train, X_test, y_train, y_test = load_and_split_data()
    
    # Ensure models directory exists
    if not os.path.exists(MODELS_DIR):
        os.makedirs(MODELS_DIR)
        print(f"Created models directory at: {MODELS_DIR}")
        
    # 2. Define pipelines for Logistic Regression and Random Forest
    pipelines = {
        'logistic_regression': Pipeline(steps=[
            ('cleaner', ChurnFeatureSelectorAndCleaner()),
            ('preprocessor', build_preprocessor()),
            ('classifier', LogisticRegression(random_state=42, max_iter=1000))
        ]),
        'random_forest': Pipeline(steps=[
            ('cleaner', ChurnFeatureSelectorAndCleaner()),
            ('preprocessor', build_preprocessor()),
            ('classifier', RandomForestClassifier(random_state=42))
        ])
    }
    
    # 3. Define hyperparameter search spaces
    param_grids = {
        'logistic_regression': {
            'classifier__C': [0.01, 0.1, 1.0, 10.0],
            'classifier__solver': ['lbfgs', 'liblinear']
        },
        'random_forest': {
            'classifier__n_estimators': [50, 100, 150],
            'classifier__max_depth': [5, 10, None],
            'classifier__min_samples_split': [2, 5]
        }
    }
    
    best_models = {}
    
    # 4. Perform GridSearchCV for each pipeline
    for name, pipeline in pipelines.items():
        print(f"\n=========================================")
        print(f"Tuning hyperparameters for {name}...")
        print(f"=========================================")
        
        # We optimize for F1-score because customer churn is typically imbalanced 
        # (non-churners far outnumber churners) and recall/precision matter.
        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grids[name],
            cv=5,
            scoring='f1',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        print(f"Best parameters for {name}: {grid_search.best_params_}")
        print(f"Best CV F1-score for {name}: {grid_search.best_score_:.4f}")
        
        best_models[name] = grid_search.best_estimator_
        
    # 5. Evaluate models on test set and select the best one
    print("\n=========================================")
    print("Evaluating models on Test Set...")
    print("=========================================")
    
    results = {}
    for name, model in best_models.items():
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        results[name] = {
            'model': model,
            'metrics': {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'roc_auc': roc_auc
            }
        }
        
        print(f"\n--- {name.upper()} Test Results ---")
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        print(f"ROC-AUC:   {roc_auc:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
    # 6. Select and save the best model based on Test F1 Score
    best_model_name = max(results, key=lambda k: results[k]['metrics']['f1'])
    best_pipeline = results[best_model_name]['model']
    best_metrics = results[best_model_name]['metrics']
    
    print(f"\n>>> Selected Best Model: {best_model_name} (F1 Score: {best_metrics['f1']:.4f}) <<<")
    
    model_save_path = os.path.join(MODELS_DIR, "best_churn_pipeline.joblib")
    joblib.dump(best_pipeline, model_save_path)
    print(f"Saved the best pipeline model to {model_save_path}")
    
    # Save a text summary of the training run
    summary_path = os.path.join(MODELS_DIR, "model_summary.txt")
    with open(summary_path, "w") as f:
        f.write("Customer Churn Model Training Run Summary\n")
        f.write("=========================================\n")
        f.write(f"Selected Best Model: {best_model_name}\n\n")
        f.write("Test Set Performance Metrics:\n")
        for metric_name, val in best_metrics.items():
            f.write(f"- {metric_name.capitalize()}: {val:.4f}\n")
        f.write("\nBest Model Hyperparameters:\n")
        # Extract best parameters from best_pipeline steps
        best_clf = best_pipeline.named_steps['classifier']
        f.write(str(best_clf.get_params()))
            
    print(f"Saved run summary to {summary_path}")
    return best_model_name, best_pipeline

if __name__ == "__main__":
    train_and_tune_models()
