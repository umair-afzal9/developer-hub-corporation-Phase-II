import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
import os
import sys

# Ensure src directory is in path
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))
from src.predict import predict_churn, MODEL_PATH

# Set page config
st.set_page_config(
    page_title="Telco Customer Churn Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern design and cards
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    .main-header {
        background: linear-gradient(135deg, #1f4068, #162447);
        padding: 30px;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin-bottom: 25px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    .card-low {
        background-color: #e2f0d9;
        border-left: 6px solid #385723;
        padding: 20px;
        border-radius: 8px;
        margin-bottom: 15px;
        box-shadow: 0 2px 5px rgba(0,0,0,0.05);
        color: #385723 !important;
    }
    .card-low h2, .card-low h3, .card-low p, .card-low strong, .card-low span {
        color: #385723 !important;
    }
    .card-medium {
        background-color: #fff2cc;
        border-left: 6px solid #bf9000;
        padding: 20px;
        border-radius: 8px;
        margin-bottom: 15px;
        box-shadow: 0 2px 5px rgba(0,0,0,0.05);
        color: #7f6000 !important;
    }
    .card-medium h2, .card-medium h3, .card-medium p, .card-medium strong, .card-medium span {
        color: #7f6000 !important;
    }
    .card-high {
        background-color: #fce4d6;
        border-left: 6px solid #c00000;
        padding: 20px;
        border-radius: 8px;
        margin-bottom: 15px;
        box-shadow: 0 2px 5px rgba(0,0,0,0.05);
        color: #c00000 !important;
    }
    .card-high h2, .card-high h3, .card-high p, .card-high strong, .card-high span {
        color: #c00000 !important;
    }
    .metric-value {
        font-size: 36px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Main Title Header
st.markdown('<div class="main-header"><h1>📊 Telco Customer Churn Prediction Dashboard</h1><p>Analyze churn risk factors and predict customer churn in real-time using optimized Scikit-learn Pipelines</p></div>', unsafe_allow_html=True)

# Check if model exists
if not os.path.exists(MODEL_PATH):
    st.error("⚠️ Trained model pipeline not found. Please train the model first by running 'python run.py' in your terminal.")
    st.stop()

# Tabs for single prediction, batch prediction, and insights
tab1, tab2, tab3 = st.tabs(["🔮 Single Customer Predictor", "📁 Batch CSV Predictor", "📈 Dataset Insights"])

with tab1:
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Customer Information Form")
        st.write("Modify the demographics and service details below:")
        
        with st.form("customer_form"):
            # Demographic information
            sub_col1, sub_col2 = st.columns(2)
            with sub_col1:
                gender = st.selectbox("Gender", ["Female", "Male"])
                senior_citizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            with sub_col2:
                partner = st.selectbox("Partner", ["Yes", "No"])
                dependents = st.selectbox("Dependents", ["Yes", "No"])
                
            st.markdown("---")
            
            # Service settings
            sub_col3, sub_col4 = st.columns(2)
            with sub_col3:
                phone_service = st.selectbox("Phone Service", ["Yes", "No"])
                multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
                internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
                online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
                online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
            with sub_col4:
                device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
                tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
                streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
                streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
                
            st.markdown("---")
            
            # Billing and Contract
            sub_col5, sub_col6 = st.columns(2)
            with sub_col5:
                contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
                paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
                payment_method = st.selectbox("Payment Method", [
                    "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
                ])
            with sub_col6:
                tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=12)
                monthly_charges = st.number_input("Monthly Charges ($)", min_value=10.0, max_value=150.0, value=65.0, step=1.0)
                
                # Auto-calculate default total charges based on monthly charges and tenure
                default_total = float(monthly_charges * tenure) if tenure > 0 else 0.0
                total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=default_total, step=50.0)
                
            submit_btn = st.form_submit_button("Predict Churn Risk")
            
    with col2:
        st.subheader("Prediction Results")
        
        # Build customer input dictionary
        input_data = {
            'customerID': 'DASHBOARD-VAL',
            'gender': gender,
            'SeniorCitizen': senior_citizen,
            'Partner': partner,
            'Dependents': dependents,
            'tenure': tenure,
            'PhoneService': phone_service,
            'MultipleLines': multiple_lines,
            'InternetService': internet_service,
            'OnlineSecurity': online_security,
            'OnlineBackup': online_backup,
            'DeviceProtection': device_protection,
            'TechSupport': tech_support,
            'StreamingTV': streaming_tv,
            'StreamingMovies': streaming_movies,
            'Contract': contract,
            'PaperlessBilling': paperless_billing,
            'PaymentMethod': payment_method,
            'MonthlyCharges': monthly_charges,
            'TotalCharges': str(total_charges) if tenure > 0 else " " # simulate empty space for new customers
        }
        
        # Run prediction
        res = predict_churn(input_data)[0]
        prob = res['churn_probability']
        pred = res['churn_prediction']
        
        # Risk Class Styling
        if prob < 0.3:
            risk_class = "card-low"
            risk_text = "LOW RISK"
            color = "#385723"
        elif prob < 0.6:
            risk_class = "card-medium"
            risk_text = "MODERATE RISK"
            color = "#bf9000"
        else:
            risk_class = "card-high"
            risk_text = "HIGH RISK"
            color = "#c00000"
            
        st.markdown(f"""
        <div class="{risk_class}">
            <h2>Risk Profile: {risk_text}</h2>
            <p>Predict Customer Churn: <strong>{"Yes" if pred == "Yes" else "No"}</strong></p>
            <p>Calculated Churn Probability: <span class="metric-value">{prob:.2%}</span></p>
        </div>
        """, unsafe_allow_html=True)
        
        # Churn probability gauge chart using Plotly
        fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = prob * 100,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Churn Probability Indicator (%)", 'font': {'size': 18}},
            gauge = {
                'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                'bar': {'color': color},
                'bgcolor': "white",
                'borderwidth': 2,
                'bordercolor': "gray",
                'steps': [
                    {'range': [0, 30], 'color': 'rgba(56, 87, 35, 0.1)'},
                    {'range': [30, 60], 'color': 'rgba(191, 144, 0, 0.1)'},
                    {'range': [60, 100], 'color': 'rgba(192, 0, 0, 0.1)'}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 50
                }
            }
        ))
        fig.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)
        
        st.info("💡 **Feature Contribution Insights:** Month-to-month contracts, lack of Tech Support / Online Security services, Fiber Optic connection, and high Monthly Charges are key statistical drivers of churn.")

with tab2:
    st.subheader("Batch Customer Predictions")
    st.write("Upload a CSV file containing customer records (excluding the target column 'Churn') to make batch predictions.")
    
    uploaded_file = st.file_uploader("Choose a CSV file...", type="csv")
    
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        st.success(f"Successfully loaded {batch_df.shape[0]} rows!")
        
        st.write("Uploaded Data Preview:")
        st.dataframe(batch_df.head())
        
        if st.button("Generate Batch Predictions"):
            with st.spinner("Processing batch dataset..."):
                try:
                    # Run predictions
                    results = predict_churn(batch_df)
                    
                    # Merge predictions back into dataframe
                    predictions_df = batch_df.copy()
                    predictions_df['Predicted_Churn'] = [r['churn_prediction'] for r in results]
                    predictions_df['Churn_Probability'] = [r['churn_probability'] for r in results]
                    
                    st.success("Batch predictions completed!")
                    
                    # Display results
                    col_b1, col_b2 = st.columns([2, 1])
                    with col_b1:
                        st.write("Prediction Results Preview:")
                        st.dataframe(predictions_df.head(100))
                    
                    with col_b2:
                        # Pie chart of predictions
                        churn_counts = predictions_df['Predicted_Churn'].value_counts()
                        fig_pie = px.pie(
                            names=churn_counts.index, 
                            values=churn_counts.values,
                            title="Predicted Churn Distribution",
                            color=churn_counts.index,
                            color_discrete_map={'No': '#385723', 'Yes': '#c00000'}
                        )
                        st.plotly_chart(fig_pie, use_container_width=True)
                        
                    # Download link
                    csv_data = predictions_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="Download Prediction Results CSV",
                        data=csv_data,
                        file_name="churn_predictions_output.csv",
                        mime="text/csv"
                    )
                except Exception as e:
                    st.error(f"Error during batch prediction: {e}")
                    st.info("Make sure the CSV has the standard columns: customerID, gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges")

with tab3:
    st.subheader("Dataset Exploratory Insights")
    st.write("Visualizations generated from the underlying cached training dataset.")
    
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "Telco-Customer-Churn.csv")
    if os.path.exists(data_path):
        @st.cache_data
        def load_insights_data():
            df = pd.read_csv(data_path)
            df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
            return df
            
        df_ins = load_insights_data()
        
        col_ins1, col_ins2 = st.columns(2)
        
        with col_ins1:
            # Tenure vs Churn
            fig_tenure = px.histogram(
                df_ins, x="tenure", color="Churn",
                title="Customer Tenure Distribution by Churn Status",
                labels={"tenure": "Tenure (Months)"},
                barmode="overlay",
                color_discrete_map={'No': '#385723', 'Yes': '#c00000'}
            )
            st.plotly_chart(fig_tenure, use_container_width=True)
            st.markdown("⚠️ **Insight:** Churn is highly concentrated in the first 1-5 months and drops off dramatically for long-term customers.")
            
        with col_ins2:
            # Contract type vs Churn
            fig_contract = px.histogram(
                df_ins, x="Contract", color="Churn",
                title="Churn Rate by Contract Type",
                barmode="group",
                color_discrete_map={'No': '#385723', 'Yes': '#c00000'}
            )
            st.plotly_chart(fig_contract, use_container_width=True)
            st.markdown("⚠️ **Insight:** Month-to-month contracts account for the vast majority of customer churn.")
            
        col_ins3, col_ins4 = st.columns(2)
        with col_ins3:
            # Internet Service vs Churn
            fig_internet = px.histogram(
                df_ins, x="InternetService", color="Churn",
                title="Churn Rate by Internet Service Provider",
                barmode="group",
                color_discrete_map={'No': '#385723', 'Yes': '#c00000'}
            )
            st.plotly_chart(fig_internet, use_container_width=True)
        with col_ins4:
            # Monthly Charges distribution
            fig_charges = px.box(
                df_ins, x="Churn", y="MonthlyCharges", color="Churn",
                title="Monthly Charges vs Churn Status",
                color_discrete_map={'No': '#385723', 'Yes': '#c00000'}
            )
            st.plotly_chart(fig_charges, use_container_width=True)
    else:
        st.info("Insights dataset not loaded. Run training first to build the cache.")
