# 🚀 Developer Hub Corporation — Phase II Machine Learning & LLM Projects

Welcome to the **Developer Hub Corporation Phase II** repository. This workspace contains a collection of production-ready machine learning, deep learning, and Large Language Model (LLM) applications designed to solve business problems ranging from customer churn prediction to automated support ticket tagging and news classification.

---

## 📂 Repository Structure

The workspace is organized into three independent projects:

| Project | Type | Description | Link |
| :--- | :--- | :--- | :--- |
| **🤖 Auto Tagging Support Tickets** | LLM / Streamlit | Classifies free-text support tickets using Google Gemini, OpenRouter, and local classifiers. | [Go to Project](./Auto%20Tagging%20Support%20Tickets%20Using%20LLM/) |
| **📰 News Topic Classifier** | BERT Fine-tuning | Fine-tunes `bert-base-uncased` on AG News dataset to classify headlines into 4 categories. | [Go to Project](./News%20Topic%20Classifier%20Using%20BERT/) |
| **📊 Customer Churn Prediction** | Scikit-learn Pipeline | Reusable end-to-end ML pipeline with hyperparameter tuning to predict customer churn. | [Go to Project](./Scikit-learn%20Pipeline%20API/) |

---

## 🛠️ General Setup Instructions

To run any of the projects, ensure you have Python 3.8+ installed. It is recommended to create a virtual environment inside each project folder or a single global virtual environment for the workspace.

### Workspace Virtual Environment Setup (Recommended)

1. **Clone/Download the repository** and navigate to the directory:
   ```bash
   cd "developer-hub corporation Phase II"
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv .venv
   ```

3. **Activate the environment**:
   * **Windows (PowerShell)**:
     ```powershell
     .venv\Scripts\Activate.ps1
     ```
   * **Windows (CMD)**:
     ```cmd
     .venv\Scripts\activate.bat
     ```
   * **Mac/Linux**:
     ```bash
     source .venv/bin/activate
     ```

---

## 💡 Projects Overview

### 1. 🤖 [Auto Tagging Support Tickets Using LLM](./Auto%20Tagging%20Support%20Tickets%20Using%20LLM/)
Classifies free-text support tickets into business categories. 
* **Key Features**: 
  - Compare performance of **Zero-Shot**, **Few-Shot**, and **Fine-Tuned** models.
  - LLM integration using Google Gemini and OpenRouter API prompts.
  - Interactive Streamlit dashboard for real-time ticket tagging.
* **Running the App**:
  ```bash
  cd "Auto Tagging Support Tickets Using LLM"
  pip install -r requirements.txt
  streamlit run app.py
  ```

---

### 2. 📰 [News Topic Classifier Using BERT](./News%20Topic%20Classifier%20Using%20BERT/)
Fine-tunes `bert-base-uncased` on the AG News dataset to classify headlines into 4 categories: *World*, *Sports*, *Business*, and *Sci/Tech*.
* **Key Features**:
  - Reaches **~94% Accuracy** and **0.94 F1-score**.
  - CLI commands for training, evaluation, and interactive predictions (REPL).
  - Gradio and Streamlit web applications for model inference.
  - *Large model checkpoints and weights are tracked via Git LFS.*
* **Running the App**:
  ```bash
  cd "News Topic Classifier Using BERT"
  pip install -r requirements.txt
  streamlit run app_streamlit.py
  ```

---

### 3. 📊 [Customer Churn Prediction ML Pipeline](./Scikit-learn%20Pipeline%20API/)
A production-ready customer churn prediction model using the Telco Customer Churn dataset and Scikit-learn Pipeline API.
* **Key Features**:
  - Custom pipeline clean-up transformer (`ChurnFeatureSelectorAndCleaner`) handling data mismatches natively.
  - Evaluates Logistic Regression and Random Forest using `GridSearchCV`.
  - Reaches **80.48% Accuracy** and **0.8412 ROC-AUC**.
  - Streamlit dashboard for predicting client churn dynamically.
* **Running the App**:
  ```bash
  cd "Scikit-learn Pipeline API"
  pip install -r requirements.txt
  python run.py --dashboard
  ```

---

## 📦 Git LFS Configuration
This project contains large model checkpoint files (e.g., `model.safetensors`, `optimizer.pt`) which are stored using **Git LFS** (Large File Storage).

If you are cloning this repository on a new machine, make sure you have Git LFS installed:
```bash
git lfs install
git lfs pull
```
