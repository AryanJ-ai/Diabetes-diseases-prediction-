import numpy as np
import pickle
import streamlit as st
import sys
import pandas as pd
from datetime import datetime
import json
import os

# Page configuration
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS with Professional Medical Color Palette
st.markdown("""
    <style>
    /* Background - Deep navy-black (#0D1B2A) */
    .stApp {
        background-color: #0D1B2A;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #1B2838;
    }
    
    /* Main content area */
    .main .block-container {
        background-color: #0D1B2A;
        color: #F8F9FA;
    }
    
    /* Text colors - Off-white (#F8F9FA) and Grey (#ADB5BD) */
    .stMarkdown, .stText, p, span, label {
        color: #F8F9FA !important;
    }
    
    /* Main header - Primary Accent (#00B4D8) */
    .main-header {
        font-size: 2.5rem;
        color: #00B4D8;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 0 0 10px rgba(0, 180, 216, 0.3);
    }
    
    /* Info boxes */
    .info-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #1B2838;
        border: 1px solid #00B4D8;
        color: #F8F9FA;
        margin: 1rem 0;
    }
    .info-box h3 {
        color: #00B4D8;
    }
    .info-box p {
        color: #ADB5BD !important;
    }
    
    /* Warning box - Secondary Accent (#90E0EF) */
    .warning-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #1B2838;
        border-left: 5px solid #90E0EF;
        color: #F8F9FA;
        margin: 1rem 0;
    }
    
    /* Success box - Healthy Green (#06D6A0) */
    .success-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #1B2838;
        border-left: 5px solid #06D6A0;
        color: #F8F9FA;
        margin: 1rem 0;
    }
    .success-box h2, .success-box h3 {
        color: #06D6A0 !important;
    }
    
    /* Danger box - Risk Red (#FF595E) */
    .danger-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #1B2838;
        border-left: 5px solid #FF595E;
        color: #F8F9FA;
        margin: 1rem 0;
    }
    .danger-box h2, .danger-box h3 {
        color: #FF595E !important;
    }
    
    /* Input fields */
    .stNumberInput input, .stSelectbox select {
        background-color: #1B2838 !important;
        color: #F8F9FA !important;
        border: 1px solid #00B4D8 !important;
    }
    
    /* Buttons - Primary Accent (#00B4D8) */
    .stButton button {
        background-color: #00B4D8;
        color: #F8F9FA;
        border: none;
        font-weight: 600;
        padding: 0.5rem 2rem;
        transition: all 0.3s ease;
    }
    
    .stButton button:hover {
        background-color: #90E0EF;
        box-shadow: 0 0 15px rgba(0, 180, 216, 0.5);
        transform: translateY(-2px);
    }
    
    /* Metrics */
    .stMetric {
        background-color: #1B2838;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #00B4D8;
    }
    
    .stMetric label {
        color: #ADB5BD !important;
    }
    
    .stMetric [data-testid="stMetricValue"] {
        color: #00B4D8 !important;
    }
    
    /* Radio buttons and other elements */
    .stRadio label, .stSelectbox label, .stNumberInput label {
        color: #F8F9FA !important;
        font-weight: 500;
    }
    
    /* Radio button options */
    .stRadio > div {
        color: #F8F9FA !important;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background-color: #1B2838;
        color: #F8F9FA !important;
        border: 1px solid #00B4D8;
    }
    
    /* Download button */
    .stDownloadButton button {
        background-color: #06D6A0;
        color: #0D1B2A;
        border: none;
        font-weight: 600;
    }
    
    .stDownloadButton button:hover {
        background-color: #90E0EF;
    }
    
    /* Info/Warning/Error messages */
    .stInfo {
        background-color: #1B2838;
        color: #F8F9FA;
        border-left: 5px solid #00B4D8;
    }
    
    .stWarning {
        background-color: #1B2838;
        color: #F8F9FA;
        border-left: 5px solid #90E0EF;
    }
    
    .stSuccess {
        background-color: #1B2838;
        color: #F8F9FA;
        border-left: 5px solid #06D6A0;
    }
    
    .stError {
        background-color: #1B2838;
        color: #F8F9FA;
        border-left: 5px solid #FF595E;
    }
    
    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 10px;
        background-color: #0D1B2A;
    }
    
    ::-webkit-scrollbar-thumb {
        background-color: #00B4D8;
        border-radius: 5px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background-color: #90E0EF;
    }
    </style>
""", unsafe_allow_html=True)

# Attempt to load pickled artifacts
try:
    loaded_scaler = pickle.load(open('C:/Users/aryan/OneDrive/Desktop/project-1/scaler_model.sav', 'rb'))
    loaded_model = pickle.load(open('C:/Users/aryan/OneDrive/Desktop/project-1/trained_model.sav', 'rb'))
except ModuleNotFoundError as e:
    missing = e.name if hasattr(e, 'name') else str(e)
    msg = f"""A required module is missing when loading model artifacts: {missing}.
This usually means you need to install the Python package into the environment that runs Streamlit. For example, if the missing module is 'sklearn', run:

    conda install -n tensorflow_env scikit-learn -y

or, if you use pip in the same environment:

    pip install scikit-learn

After installing, restart the Streamlit process.
Original error: {repr(e)}
"""
    print(msg, file=sys.stderr)
    raise
except Exception as e:
    print("Failed to load model artifacts:", repr(e), file=sys.stderr)
    raise

# Initialize session state for history
if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = []

# Reference ranges for health parameters
REFERENCE_RANGES = {
    'Glucose': {'normal': (70, 100), 'prediabetes': (100, 125), 'diabetes': (126, float('inf'))},
    'BloodPressure': {'normal': (0, 80), 'elevated': (80, 90), 'high': (90, float('inf'))},
    'BMI': {'underweight': (0, 18.5), 'normal': (18.5, 24.9), 'overweight': (25, 29.9), 'obese': (30, float('inf'))},
    'Age': {'young': (0, 30), 'middle': (30, 60), 'senior': (60, float('inf'))}
}

def get_health_status(param, value):
    """Get health status based on parameter value"""
    if param not in REFERENCE_RANGES:
        return "N/A", "⚪"
    
    ranges = REFERENCE_RANGES[param]
    for status, (min_val, max_val) in ranges.items():
        if min_val <= value < max_val:
            if status in ['normal', 'young', 'middle']:
                return status.capitalize(), "🟢"
            elif status in ['elevated', 'prediabetes', 'overweight']:
                return status.capitalize(), "🟡"
            else:
                return status.capitalize(), "🔴"
    return "N/A", "⚪"

def calculate_risk_score(input_data):
    """Calculate overall diabetes risk score"""
    pregnancies, glucose, bp, skin, insulin, bmi, dpf, age = input_data
    
    risk_score = 0
    risk_factors = []
    
    # Glucose risk
    if glucose >= 126:
        risk_score += 40
        risk_factors.append("Very high glucose level")
    elif glucose >= 100:
        risk_score += 20
        risk_factors.append("Elevated glucose level")
    
    # BMI risk
    if bmi >= 30:
        risk_score += 20
        risk_factors.append("Obesity")
    elif bmi >= 25:
        risk_score += 10
        risk_factors.append("Overweight")
    
    # Age risk
    if age >= 45:
        risk_score += 10
        risk_factors.append("Age over 45")
    
    # Blood pressure risk
    if bp >= 90:
        risk_score += 10
        risk_factors.append("High blood pressure")
    elif bp >= 80:
        risk_score += 5
        risk_factors.append("Elevated blood pressure")
    
    # Diabetes Pedigree Function
    if dpf >= 0.5:
        risk_score += 15
        risk_factors.append("Strong family history")
    
    # Pregnancies (for women)
    if pregnancies >= 3:
        risk_score += 5
        risk_factors.append("Multiple pregnancies")
    
    return min(risk_score, 100), risk_factors

def diabetes_prediction(input_data): 
    """Make diabetes prediction with probability"""
    input_data_as_numpy_array = np.asarray(input_data)
    input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)
    std_data = loaded_scaler.transform(input_data_reshaped)
    
    prediction = loaded_model.predict(std_data)
    
    # Get probability if available
    try:
        probability = loaded_model.predict_proba(std_data)
        confidence = probability[0][prediction[0]] * 100
    except:
        confidence = None
    
    return prediction[0], confidence

def save_prediction_history(input_data, result, risk_score):
    """Save prediction to history"""
    record = {
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'input_data': input_data,
        'result': result,
        'risk_score': risk_score
    }
    st.session_state.prediction_history.append(record)

def export_history_to_csv():
    """Export prediction history to CSV"""
    if st.session_state.prediction_history:
        df_list = []
        for record in st.session_state.prediction_history:
            row = {
                'Timestamp': record['timestamp'],
                'Pregnancies': record['input_data'][0],
                'Glucose': record['input_data'][1],
                'Blood Pressure': record['input_data'][2],
                'Skin Thickness': record['input_data'][3],
                'Insulin': record['input_data'][4],
                'BMI': record['input_data'][5],
                'Diabetes Pedigree Function': record['input_data'][6],
                'Age': record['input_data'][7],
                'Result': record['result'],
                'Risk Score': record['risk_score']
            }
            df_list.append(row)
        return pd.DataFrame(df_list)
    return None

def main():
    # Sidebar for navigation and information
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/000000/health-checkup.png", width=100)
        st.title("Navigation")
        page = st.radio("Go to", ["🏠 Home", "📊 Prediction", "📈 History", "ℹ️ About"])
        
        st.markdown("---")
        st.markdown("### Quick Info")
        st.info("This system uses machine learning to predict diabetes risk based on medical parameters.")
        
        st.markdown("---")
        st.markdown("### Tips for Accuracy")
        st.markdown("""
        - Fasting glucose is most accurate
        - Measure BP while seated
        - Take multiple readings
        - Consult a doctor for confirmation
        """)
    
    # Main content based on selected page
    if page == "🏠 Home":
        show_home_page()
    elif page == "📊 Prediction":
        show_prediction_page()
    elif page == "📈 History":
        show_history_page()
    else:
        show_about_page()

def show_home_page():
    """Display home page"""
    st.markdown('<h1 class="main-header">🏥 Diabetes Prediction System</h1>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="info-box">
            <h3>🎯 Accurate Predictions</h3>
            <p>ML-powered diabetes risk assessment based on clinical parameters</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="info-box">
            <h3>📊 Risk Analysis</h3>
            <p>Detailed risk score calculation with personalized recommendations</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="info-box">
            <h3>📈 Track History</h3>
            <p>Save and export your prediction history for medical records</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.subheader("🩺 What is Diabetes?")
    st.write("""
    Diabetes is a chronic disease that occurs when the pancreas cannot produce enough insulin or when 
    the body cannot effectively use the insulin it produces. This leads to elevated blood glucose levels, 
    which over time can damage many body systems.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("⚠️ Risk Factors")
        st.markdown("""
        - Family history of diabetes
        - Overweight or obesity
        - Age 45 or older
        - Physical inactivity
        - High blood pressure
        - Abnormal cholesterol levels
        - History of gestational diabetes
        """)
    
    with col2:
        st.subheader("🔍 Common Symptoms")
        st.markdown("""
        - Increased thirst and urination
        - Unexplained weight loss
        - Extreme fatigue
        - Blurred vision
        - Slow-healing sores
        - Frequent infections
        - Tingling in hands or feet
        """)
    
    st.info("💡 **Note:** This tool is for educational purposes. Always consult healthcare professionals for medical advice.")

def show_prediction_page():
    """Display prediction page"""
    st.markdown('<h1 class="main-header">📊 Diabetes Prediction</h1>', unsafe_allow_html=True)
    
    # Input method selection
    input_method = st.radio("Choose input method:", ["Manual Entry", "Quick Presets"])
    
    if input_method == "Quick Presets":
        preset = st.selectbox("Select a preset scenario:", 
                            ["Custom", "Low Risk Profile", "Moderate Risk Profile", "High Risk Profile"])
        
        presets = {
            "Low Risk Profile": [0, 85, 70, 20, 80, 22.0, 0.2, 25],
            "Moderate Risk Profile": [2, 110, 80, 25, 100, 27.0, 0.4, 35],
            "High Risk Profile": [5, 140, 90, 35, 150, 32.0, 0.7, 50]
        }
        
        if preset != "Custom":
            default_values = presets[preset]
        else:
            default_values = [0, 100, 70, 20, 80, 25.0, 0.3, 30]
    else:
        default_values = [0, 100, 70, 20, 80, 25.0, 0.3, 30]
    
    st.markdown("### Enter Patient Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        pregnancies = st.number_input('Number of Pregnancies', min_value=0, max_value=20, 
                                     value=int(default_values[0]),
                                     help="Number of times pregnant (0 for men)")
        glucose = st.number_input('Glucose Level (mg/dL)', min_value=0, max_value=300, 
                                 value=int(default_values[1]),
                                 help="Plasma glucose concentration (fasting: 70-100 normal)")
        bp = st.number_input('Blood Pressure (mm Hg)', min_value=0, max_value=200, 
                           value=int(default_values[2]),
                           help="Diastolic blood pressure (60-80 normal)")
        skin = st.number_input('Skin Thickness (mm)', min_value=0, max_value=100, 
                             value=int(default_values[3]),
                             help="Triceps skin fold thickness")
    
    with col2:
        insulin = st.number_input('Insulin Level (μU/mL)', min_value=0, max_value=900, 
                                value=int(default_values[4]),
                                help="2-hour serum insulin (16-166 normal)")
        bmi = st.number_input('BMI (kg/m²)', min_value=0.0, max_value=70.0, 
                            value=float(default_values[5]), format="%.1f",
                            help="Body Mass Index (18.5-24.9 normal)")
        dpf = st.number_input('Diabetes Pedigree Function', min_value=0.0, max_value=2.5, 
                            value=float(default_values[6]), format="%.2f",
                            help="Genetic likelihood (0.2-0.4 average)")
        age = st.number_input('Age (years)', min_value=1, max_value=120, 
                            value=int(default_values[7]),
                            help="Age in years")
    
    # Display health status indicators
    st.markdown("### 📋 Health Status Overview")
    col1, col2, col3, col4 = st.columns(4)
    
    glucose_status, glucose_icon = get_health_status('Glucose', glucose)
    bp_status, bp_icon = get_health_status('BloodPressure', bp)
    bmi_status, bmi_icon = get_health_status('BMI', bmi)
    age_status, age_icon = get_health_status('Age', age)
    
    col1.metric("Glucose", f"{glucose} mg/dL", glucose_icon + " " + glucose_status)
    col2.metric("Blood Pressure", f"{bp} mm Hg", bp_icon + " " + bp_status)
    col3.metric("BMI", f"{bmi:.1f}", bmi_icon + " " + bmi_status)
    col4.metric("Age Category", age_status, age_icon)
    
    st.markdown("---")
    
    # Prediction button
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        predict_button = st.button('🔬 Analyze Diabetes Risk')
    
    if predict_button:
        input_values = [pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]
        
        # Validate inputs
        if glucose == 0 or bmi == 0 or age == 0:
            st.error("⚠️ Please enter valid values for Glucose, BMI, and Age (cannot be 0)")
        else:
            with st.spinner('Analyzing data...'):
                # Make prediction
                prediction, confidence = diabetes_prediction(input_values)
                
                # Calculate risk score
                risk_score, risk_factors = calculate_risk_score(input_values)
                
                # Save to history
                result = 'Diabetic' if prediction == 1 else 'Non-Diabetic'
                save_prediction_history(input_values, result, risk_score)
                
                # Display results
                st.markdown("---")
                st.markdown("### 🎯 Prediction Results")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    if prediction == 1:
                        st.markdown("""
                        <div class="danger-box">
                            <h3>⚠️ High Risk</h3>
                            <h2>Diabetic</h2>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown("""
                        <div class="success-box">
                            <h3>✅ Low Risk</h3>
                            <h2>Non-Diabetic</h2>
                        </div>
                        """, unsafe_allow_html=True)
                
                with col2:
                    if confidence:
                        st.metric("Confidence Level", f"{confidence:.1f}%")
                    st.metric("Risk Score", f"{risk_score}/100")
                
                with col3:
                    if risk_score < 30:
                        risk_level = "Low"
                        risk_color = "success"
                    elif risk_score < 60:
                        risk_level = "Moderate"
                        risk_color = "warning"
                    else:
                        risk_level = "High"
                        risk_color = "danger"
                    
                    st.markdown(f"**Overall Risk Level**")
                    st.markdown(f"### {risk_level}")
                
                # Risk factors
                if risk_factors:
                    st.markdown("### ⚠️ Identified Risk Factors")
                    for i, factor in enumerate(risk_factors, 1):
                        st.warning(f"{i}. {factor}")
                
                # Recommendations
                st.markdown("### 💡 Recommendations")
                
                if prediction == 1 or risk_score >= 60:
                    st.error("""
                    **Immediate Actions Required:**
                    - Consult an endocrinologist or healthcare provider immediately
                    - Get comprehensive blood tests (HbA1c, fasting glucose)
                    - Start monitoring blood glucose regularly
                    - Review diet and lifestyle with a professional
                    """)
                elif risk_score >= 30:
                    st.warning("""
                    **Preventive Measures:**
                    - Schedule a check-up with your doctor
                    - Increase physical activity (150 min/week)
                    - Adopt a balanced, low-sugar diet
                    - Monitor weight and maintain healthy BMI
                    - Regular health screenings
                    """)
                else:
                    st.success("""
                    **Maintain Healthy Lifestyle:**
                    - Continue regular exercise routine
                    - Maintain balanced diet
                    - Annual health check-ups
                    - Monitor weight and stay active
                    """)
                
                # Download report option
                st.markdown("---")
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("📥 Download Detailed Report"):
                        report = f"""
DIABETES PREDICTION REPORT
Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
{'='*50}

PATIENT INFORMATION:
- Pregnancies: {pregnancies}
- Glucose Level: {glucose} mg/dL
- Blood Pressure: {bp} mm Hg
- Skin Thickness: {skin} mm
- Insulin Level: {insulin} μU/mL
- BMI: {bmi:.1f} kg/m²
- Diabetes Pedigree Function: {dpf:.2f}
- Age: {age} years

PREDICTION RESULTS:
- Result: {result}
- Risk Score: {risk_score}/100
- Risk Level: {risk_level}
{'- Confidence: ' + f'{confidence:.1f}%' if confidence else ''}

RISK FACTORS IDENTIFIED:
{chr(10).join('- ' + factor for factor in risk_factors) if risk_factors else '- None identified'}

{'='*50}
DISCLAIMER: This is an AI-based prediction tool for educational 
purposes only. Always consult healthcare professionals for 
medical advice and diagnosis.
                        """
                        st.download_button(
                            label="Download Report",
                            data=report,
                            file_name=f"diabetes_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                            mime="text/plain"
                        )

def show_history_page():
    """Display prediction history"""
    st.markdown('<h1 class="main-header">📈 Prediction History</h1>', unsafe_allow_html=True)
    
    if not st.session_state.prediction_history:
        st.info("No predictions yet. Go to the Prediction page to make your first analysis.")
    else:
        st.success(f"Total Predictions: {len(st.session_state.prediction_history)}")
        
        # Export options
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("📊 Export to CSV"):
                df = export_history_to_csv()
                if df is not None:
                    csv = df.to_csv(index=False)
                    st.download_button(
                        label="Download CSV",
                        data=csv,
                        file_name=f"diabetes_predictions_{datetime.now().strftime('%Y%m%d')}.csv",
                        mime="text/csv"
                    )
        
        with col2:
            if st.button("🗑️ Clear History"):
                st.session_state.prediction_history = []
                st.rerun()
        
        st.markdown("---")
        
        # Display history
        for idx, record in enumerate(reversed(st.session_state.prediction_history)):
            with st.expander(f"📋 Prediction #{len(st.session_state.prediction_history) - idx} - {record['timestamp']}"):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**Input Parameters:**")
                    params = ['Pregnancies', 'Glucose', 'Blood Pressure', 'Skin Thickness', 
                             'Insulin', 'BMI', 'Diabetes Pedigree Function', 'Age']
                    for param, value in zip(params, record['input_data']):
                        st.text(f"{param}: {value}")
                
                with col2:
                    st.markdown("**Results:**")
                    result_color = "🔴" if record['result'] == 'Diabetic' else "🟢"
                    st.markdown(f"{result_color} **Result:** {record['result']}")
                    st.markdown(f"**Risk Score:** {record['risk_score']}/100")
                    
                    risk_level = "Low" if record['risk_score'] < 30 else "Moderate" if record['risk_score'] < 60 else "High"
                    st.markdown(f"**Risk Level:** {risk_level}")

def show_about_page():
    """Display about page"""
    st.markdown('<h1 class="main-header">ℹ️ About This System</h1>', unsafe_allow_html=True)
    
    st.markdown("""
    ### 🎯 Purpose
    This Diabetes Prediction System uses machine learning algorithms to assess the risk of diabetes 
    based on various medical parameters. It's designed to provide quick, preliminary assessments 
    that can help identify individuals who may benefit from further medical evaluation.
    
    ### 🔬 How It Works
    The system uses a trained machine learning model that analyzes eight key health parameters:
    - **Pregnancies:** Number of times pregnant (relevant for gestational diabetes history)
    - **Glucose:** Plasma glucose concentration
    - **Blood Pressure:** Diastolic blood pressure measurement
    - **Skin Thickness:** Triceps skin fold thickness
    - **Insulin:** 2-Hour serum insulin level
    - **BMI:** Body Mass Index (weight in kg / height in m²)
    - **Diabetes Pedigree Function:** Genetic likelihood based on family history
    - **Age:** Age in years
    
    ### 📊 Model Information
    - **Algorithm:** Support Vector Machine (SVM) / Logistic Regression
    - **Training Dataset:** Pima Indians Diabetes Database
    - **Features:** Standardized using Standard Scaler
    - **Output:** Binary classification (Diabetic / Non-Diabetic)
    
    ### ⚠️ Important Disclaimers
    """)
    
    st.warning("""
    **Medical Disclaimer:**
    - This tool is for educational and informational purposes only
    - It is NOT a substitute for professional medical advice, diagnosis, or treatment
    - Always seek the advice of your physician or qualified health provider
    - Never disregard professional medical advice or delay seeking it because of this tool
    - The predictions are based on statistical models and may not be 100% accurate
    """)
    
    st.markdown("""
    ### 👨‍💻 Developer Information
    **Created by:** ARYAN  
    **Version:** 2.0 Enhanced  
    **Last Updated:** 2025
    
    ### 📧 Contact & Support
    For questions, feedback, or support, please consult with healthcare professionals 
    for medical advice and diabetes management.
    
    ### 🙏 Acknowledgments
    - Pima Indians Diabetes Database
    - Scikit-learn Library
    - Streamlit Framework
    - Medical community for reference ranges and guidelines
    """)

if __name__ == '__main__':
    main()