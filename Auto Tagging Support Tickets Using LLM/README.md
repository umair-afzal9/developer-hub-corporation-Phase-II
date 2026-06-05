# Auto Tagging Support Tickets Using LLM

This project automatically classifies free-text support tickets into categories using Google Gemini or OpenRouter (via prompt engineering) and compares the performance of Zero-Shot, Few-Shot, and a local Fine-Tuned machine learning classifier.

## How to Run

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Streamlit application**:
   ```bash
   streamlit run app.py
   ```

3. **Access the dashboard**:
   Open your web browser and go to `http://localhost:8501`.
