import streamlit as st
import pandas as pd
import numpy as np
import joblib
import requests
from io import BytesIO

# Page config
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

# Title
st.title("🎓 Student Performance Predictor")
st.markdown("---")

# Load model from GitHub or Drive
@st.cache_resource
def load_model():
    # Option 1: Load from URL (if you host files online)
    # model_url = "https://your-storage.com/model.pkl"
    # response = requests.get(model_url)
    # model = joblib.load(BytesIO(response.content))
    
    # Option 2: Upload files directly
    uploaded_model = st.file_uploader("Upload model file", type=['pkl'], key='model')
    uploaded_scaler = st.file_uploader("Upload scaler file", type=['pkl'], key='scaler')
    uploaded_encoders = st.file_uploader("Upload encoders file", type=['pkl'], key='encoders')
    
    if uploaded_model and uploaded_scaler and uploaded_encoders:
        model = joblib.load(uploaded_model)
        scaler = joblib.load(uploaded_scaler)
        encoders = joblib.load(uploaded_encoders)
        return model, scaler, encoders
    return None, None, None

# Sidebar inputs
with st.sidebar:
    st.header("📝 Student Details")
    
    gender = st.selectbox("Gender", ["female", "male"])
    race = st.selectbox("Race/Ethnicity", ["group A", "group B", "group C", "group D", "group E"])
    
    parental_edu = st.selectbox(
        "Parental Education",
        ["some high school", "high school", "some college", 
         "associate's degree", "bachelor's degree", "master's degree"]
    )
    
    lunch = st.selectbox("Lunch Type", ["standard", "free/reduced"])
    test_prep = st.selectbox("Test Preparation", ["none", "completed"])
    
    st.markdown("---")
    st.header("📊 Test Scores")
    
    math_score = st.slider("Math Score", 0, 100, 70)
    reading_score = st.slider("Reading Score", 0, 100, 70)
    writing_score = st.slider("Writing Score", 0, 100, 70)

# Main content
model, scaler, encoders = load_model()

if model is not None and scaler is not None and encoders is not None:
    # Feature columns
    feature_cols = [
        'gender_encoded', 'race/ethnicity_encoded', 'parental level of education_encoded',
        'lunch_encoded', 'test preparation course_encoded', 'math score',
        'writing score', 'math_reading_diff', 'reading_writing_diff'
    ]
    
    # Prepare data
    student_data = {
        'gender': gender,
        'race/ethnicity': race,
        'parental level of education': parental_edu,
        'lunch': lunch,
        'test preparation course': test_prep,
        'math score': math_score,
        'reading score': reading_score,
        'writing score': writing_score
    }
    
    df_input = pd.DataFrame([student_data])
    
    # Encode
    for col in ['gender', 'race/ethnicity', 'parental level of education', 'lunch', 'test preparation course']:
        df_input[col + '_encoded'] = encoders[col].transform(df_input[col])
    
    # Create features
    df_input['math_reading_diff'] = abs(df_input['math score'] - df_input['reading score']) / 100
    df_input['reading_writing_diff'] = abs(df_input['reading score'] - df_input['writing score']) / 100
    
    # Select features
    X_input = pd.DataFrame()
    for col in feature_cols:
        X_input[col] = df_input[col]
    
    # Scale
    X_scaled = scaler.transform(X_input)
    
    # Predict
    prediction = model.predict(X_scaled)[0]
    probability = model.predict_proba(X_scaled)[0]
    
    avg_score = (math_score + reading_score + writing_score) / 3
    
    # Display results in columns
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Average Score", f"{avg_score:.1f}")
    
    with col2:
        st.metric("Pass Probability", f"{probability[1]:.1%}")
    
    with col3:
        st.metric("Fail Probability", f"{probability[0]:.1%}")
    
    # Prediction card
    if prediction == 1:
        st.success("### ✅ STUDENT IS PREDICTED TO PASS")
        
        # Progress bar
        st.progress(int(probability[1] * 100))
        
        # Risk assessment
        if probability[1] >= 0.8:
            st.info("🌟 Excellent chance of success!")
        elif probability[1] >= 0.6:
            st.info("👍 Good chance of passing")
    else:
        st.error("### ❌ STUDENT IS PREDICTED TO FAIL")
        
        # Progress bar
        st.progress(int(probability[0] * 100))
        
        # Risk assessment
        if probability[0] >= 0.8:
            st.warning("⚠️ Critical - Immediate intervention needed")
        elif probability[0] >= 0.6:
            st.warning("📌 At-risk - Additional support recommended")
    
    # Recommendations
    st.markdown("---")
    st.subheader("📋 Recommendations")
    
    if prediction == 1:
        if probability[1] > 0.9:
            st.write("• Consider advanced placement or enrichment programs")
            st.write("• Encourage participation in academic competitions")
        else:
            st.write("• Regular monitoring recommended")
            st.write("• Maintain current study habits")
    else:
        st.write("• Schedule one-on-one tutoring sessions")
        st.write("• Enroll in test preparation course")
        st.write("• Meet with academic counselor")
        if lunch == "free/reduced":
            st.write("• Check for available academic support programs")
    
    # Feature importance (if available)
    if hasattr(model, 'feature_importances_'):
        st.markdown("---")
        st.subheader("🔍 Key Factors")
        
        importance_df = pd.DataFrame({
            'Feature': feature_cols,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=False).head(3)
        
        for _, row in importance_df.iterrows():
            st.write(f"• **{row['Feature']}**: {row['Importance']:.1%} importance")
else:
    st.info("👈 Please upload your model files in the sidebar to begin")

# Footer
st.markdown("---")
st.markdown("Made with ❤️ for Student Success")