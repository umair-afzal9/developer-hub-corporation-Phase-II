import os
import json
import time
import re
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import google.generativeai as genai

# Default categories
CATEGORIES = ["Billing", "Technical Support", "Bug Report", "Feature Request", "Account Access"]

# Static Few-Shot Examples
FEW_SHOT_EXAMPLES = [
    {
        "text": "Hi, I noticed an extra charge of $29 on my invoice this month. I believe I was billed twice. Please check and refund.",
        "tag1": "Billing", "score1": 0.98,
        "tag2": "Technical Support", "score2": 0.01,
        "tag3": "Account Access", "score3": 0.01
    },
    {
        "text": "Our API integrations are throwing a 504 gateway timeout when connecting to your sandbox. Please advise.",
        "tag1": "Technical Support", "score1": 0.95,
        "tag2": "Bug Report", "score2": 0.04,
        "tag3": "Feature Request", "score3": 0.01
    },
    {
        "text": "The login page password reset button does not click in Internet Explorer. Nothing happens when pressed.",
        "tag1": "Bug Report", "score1": 0.92,
        "tag2": "Account Access", "score2": 0.06,
        "tag3": "Technical Support", "score3": 0.02
    },
    {
        "text": "It would be great if you guys could support exporting invoice data to Google Sheets automatically.",
        "tag1": "Feature Request", "score1": 0.94,
        "tag2": "Billing", "score2": 0.04,
        "tag3": "Technical Support", "score3": 0.02
    },
    {
        "text": "I got locked out of my admin console because of too many incorrect password tries. Please unlock my account.",
        "tag1": "Account Access", "score1": 0.97,
        "tag2": "Technical Support", "score2": 0.02,
        "tag3": "Bug Report", "score3": 0.01
    }
]

# Keyword-based Heuristics for Mock Classifier
KEYWORDS = {
    "Billing": ["charge", "refund", "bill", "invoice", "price", "credit card", "payment", "cancel", "downgrade", "premium", "cost", "subscription"],
    "Technical Support": ["api", "webhook", "latency", "crm", "database", "timeout", "domain", "ssl", "server", "ip", "cors", "whitelisting", "slow", "integration", "port"],
    "Bug Report": ["button", "responsive", "crash", "error", "overlap", "blank", "broken", "glitch", "fail", "bug", "unresponsive", "fails", "doesn't work", "500", "404"],
    "Feature Request": ["feature", "slack", "integration", "dark mode", "export", "bulk", "yubikey", "shortcut", "widget", "request", "suggest", "sheets", "csv", "add"],
    "Account Access": ["password", "lock", "mfa", "login", "auth", "2fa", "unauthorized", "sign up", "register", "forgot", "credentials", "otp", "reset", "email"]
}

def clean_json_string(text):
    """
    Extracts JSON from text containing markdown backticks or extra text.
    """
    text = text.strip()
    # Find block wrapped in ```json ... ```
    match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1)
    # If no backticks, try to extract from first '{' to last '}'
    match = re.search(r'(\{.*\})', text, re.DOTALL)
    if match:
        return match.group(1)
    return text

def mock_classify(text, categories=CATEGORIES):
    """
    A smart local fallback classifier that uses keyword counting and TF-IDF style heuristics
    to simulate LLM classification when no API key is provided.
    """
    scores = {}
    text_lower = text.lower()
    
    for cat in categories:
        score = 0.05  # baseline score
        keywords = KEYWORDS.get(cat, [])
        for kw in keywords:
            if kw in text_lower:
                score += 0.35
        scores[cat] = score
        
    # Softmax-like normalization
    exp_scores = {c: np.exp(s) for c, s in scores.items()}
    sum_exp = sum(exp_scores.values())
    norm_scores = {c: float(exp_scores[c] / sum_exp) for c in categories}
    
    # Sort and return top 3
    sorted_predictions = sorted(norm_scores.items(), key=lambda x: x[1], reverse=True)
    
    predictions = []
    for tag, score in sorted_predictions[:3]:
        predictions.append({
            "tag": tag,
            "confidence": round(score, 3)
        })
        
    # Ensure we always return 3
    while len(predictions) < 3:
        used_tags = [p["tag"] for p in predictions]
        remaining = [c for c in categories if c not in used_tags]
        predictions.append({
            "tag": remaining[0],
            "confidence": 0.01
        })
        
    return {"predictions": predictions}

def make_zero_shot_prompt(ticket_text, categories=CATEGORIES):
    categories_str = ", ".join(categories)
    return f"""You are an expert customer support ticket classifier.
Your task is to classify the following support ticket into the top 3 most relevant categories from this list: [{categories_str}].

For each of the top 3 categories, assign a confidence score between 0.0 and 1.0 representing the probability that the ticket belongs to that category.

Output your response ONLY as a valid JSON object matching the following structure:
{{
  "predictions": [
    {{"tag": "Category Name 1", "confidence": 0.95}},
    {{"tag": "Category Name 2", "confidence": 0.15}},
    {{"tag": "Category Name 3", "confidence": 0.05}}
  ]
}}

Ensure no extra text, markdown formatting, or explanation is outside the JSON block. Do not include markdown code block formatting like ```json.

Support Ticket:
"{ticket_text}"

JSON Response:"""

def make_few_shot_prompt(ticket_text, categories=CATEGORIES, examples=FEW_SHOT_EXAMPLES):
    categories_str = ", ".join(categories)
    
    examples_str = ""
    for ex in examples:
        examples_str += f"""Ticket: "{ex['text']}"
Response:
{{
  "predictions": [
    {{"tag": "{ex['tag1']}", "confidence": {ex['score1']}}},
    {{"tag": "{ex['tag2']}", "confidence": {ex['score2']}}},
    {{"tag": "{ex['tag3']}", "confidence": {ex['score3']}}}
  ]
}}
---
"""
    
    return f"""You are an expert customer support ticket classifier.
Your task is to classify the support ticket into the top 3 most relevant categories from this list: [{categories_str}].

For each of the top 3 categories, assign a confidence score between 0.0 and 1.0.

Here are a few examples of tickets and the expected JSON response:

{examples_str}
Now, classify the following support ticket and return the response in the exact same JSON format:

Ticket: "{ticket_text}"
Response:"""

def query_gemini(prompt, api_key, model_name="gemini-1.5-flash"):
    """
    Sends a query to Gemini API and parses the JSON response.
    """
    if not api_key:
        raise ValueError("API Key is missing.")
        
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(model_name)
        
        # Configure generating parameter for JSON if supported, or just prompt
        response = model.generate_content(
            prompt,
            generation_config={"response_mime_type": "application/json"}
        )
        
        raw_text = response.text
        cleaned_text = clean_json_string(raw_text)
        data = json.loads(cleaned_text)
        return data
    except Exception as e:
        raise RuntimeError(f"Gemini API request failed: {str(e)}")

def query_openrouter(prompt, api_key, model_name="google/gemini-2.5-flash:free"):
    """
    Sends a query to OpenRouter API using the openai client.
    """
    if not api_key:
        raise ValueError("OpenRouter API Key is missing.")
        
    try:
        from openai import OpenAI
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key
        )
        
        # OpenRouter support configuration
        try:
            # Attempt with response_format constraint
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"}
            )
        except Exception:
            # Fallback if model doesn't support response_format
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            
        raw_text = response.choices[0].message.content
        cleaned_text = clean_json_string(raw_text)
        data = json.loads(cleaned_text)
        return data
    except Exception as e:
        raise RuntimeError(f"OpenRouter API request failed: {str(e)}")

def classify_ticket(text, api_key=None, mode="Zero-Shot", provider="Google Gemini", model_name="gemini-1.5-flash", categories=CATEGORIES):
    """
    Wrapper classification function that routes to LLM or Mock.
    Returns: (dict, float_elapsed_time, str_prompt_sent)
    """
    start_time = time.time()
    prompt = ""
    
    # If no api_key, execute local mock classifier (Demo Mode)
    if not api_key:
        time.sleep(0.3) # Simulate network lag slightly
        result = mock_classify(text, categories)
        elapsed = time.time() - start_time
        return result, elapsed, "DEMO MODE (No API Key) - Local Keyword Model Used"
        
    if mode == "Zero-Shot":
        prompt = make_zero_shot_prompt(text, categories)
    else:
        prompt = make_few_shot_prompt(text, categories)
        
    try:
        if provider == "Google Gemini":
            result = query_gemini(prompt, api_key, model_name)
        elif provider == "OpenRouter":
            result = query_openrouter(prompt, api_key, model_name)
        else:
            raise ValueError(f"Unknown provider: {provider}")
            
        elapsed = time.time() - start_time
        return result, elapsed, prompt
    except Exception as e:
        # Return fallback with error indication
        elapsed = time.time() - start_time
        fallback = mock_classify(text, categories)
        fallback["error"] = str(e)
        return fallback, elapsed, prompt

# --- Local Fine-Tuned Model Logic ---
class LocalClassifierPipeline:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english', ngram_range=(1, 2))
        self.classifier = LogisticRegression(C=1.0, max_iter=500, class_weight='balanced')
        self.classes_ = []
        self.is_trained = False
        
    def train(self, texts, labels):
        X = self.vectorizer.fit_transform(texts)
        self.classifier.fit(X, labels)
        self.classes_ = list(self.classifier.classes_)
        self.is_trained = True
        
    def predict_single(self, text):
        if not self.is_trained:
            raise ValueError("Model is not trained.")
        X = self.vectorizer.transform([text])
        probabilities = self.classifier.predict_proba(X)[0]
        
        # Zip classes with their probabilities
        results = list(zip(self.classes_, probabilities))
        # Sort by probability descending
        results = sorted(results, key=lambda x: x[1], reverse=True)
        
        predictions = []
        for tag, prob in results[:3]:
            predictions.append({
                "tag": tag,
                "confidence": round(float(prob), 3)
            })
            
        return {"predictions": predictions}

def run_fine_tuned_training(csv_path="support_tickets.csv"):
    """
    Trains the local model on the generated support tickets.
    Returns: pipeline_object, dict_metrics, df_test_results
    """
    if not os.path.exists(csv_path):
        # Create it if it doesn't exist
        from dataset import generate_dataset
        generate_dataset(output_path=csv_path)
        
    df = pd.read_csv(csv_path)
    
    # Train / Test split (80% / 20%)
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["True Tag"])
    
    pipeline = LocalClassifierPipeline()
    pipeline.train(train_df["Text"].tolist(), train_df["True Tag"].tolist())
    
    # Evaluate on test set
    test_texts = test_df["Text"].tolist()
    true_labels = test_df["True Tag"].tolist()
    
    predictions = []
    latencies = []
    
    for text in test_texts:
        t0 = time.time()
        pred = pipeline.predict_single(text)
        latencies.append(time.time() - t0)
        
        # The top prediction (index 0) is the predicted label
        top_pred = pred["predictions"][0]["tag"]
        predictions.append(top_pred)
        
    accuracy = accuracy_score(true_labels, predictions)
    report = classification_report(true_labels, predictions, output_dict=True, zero_division=0)
    
    metrics = {
        "accuracy": accuracy,
        "classification_report": report,
        "avg_latency_ms": float(np.mean(latencies) * 1000)
    }
    
    # Add predicted tags and scores to test df
    test_results = test_df.copy()
    test_results["Predicted Tag"] = predictions
    test_results["Is Correct"] = test_results["True Tag"] == test_results["Predicted Tag"]
    
    return pipeline, metrics, test_results
