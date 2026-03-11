import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load the trained model
model = joblib.load('insurance_model.pkl')

st.title("Medical Insurance Cost Predictor")
st.markdown("Predict your insurance charges based on personal characteristics and health metrics.")

# Sidebar/Inputs
st.sidebar.header("User Information")
age = st.sidebar.slider("Age", 18, 100, 30)
sex = st.sidebar.selectbox("Sex", ['female', 'male'])
bmi = st.sidebar.number_input("BMI", value=25.0, step=0.1)
children = st.sidebar.slider("Number of Children", 0, 5, 0)
smoker = st.sidebar.selectbox("Smoker", ['yes', 'no'])
region = st.sidebar.selectbox("Region", ['southwest', 'southeast', 'northwest', 'northeast'])

# Feature Engineering for the input
def get_bmi_cat(val):
    if val < 18.5: return 'Underweight'
    elif 18.5 <= val < 25: return 'Normal'
    elif 25 <= val < 30: return 'Overweight'
    else: return 'Obese'

def get_age_grp(val):
    if val <= 30: return '18-30'
    elif val <= 45: return '31-45'
    elif val <= 60: return '46-60'
    else: return '60+'

bmi_cat = get_bmi_cat(bmi)
age_grp = get_age_grp(age)
smoker_numeric = 1 if smoker == 'yes' else 0
interaction = smoker_numeric * bmi

# Create input DataFrame
input_data = pd.DataFrame({
    'age': [age],
    'sex': [sex],
    'bmi': [bmi],
    'children': [children],
    'smoker': [smoker],
    'region': [region],
    'bmi_category': [bmi_cat],
    'age_group': [age_grp],
    'smoker_bmi_interaction': [interaction]
})

if st.button("Calculate Charges"):
    prediction = model.predict(input_data)[0]
    st.success(f"The estimated medical insurance cost is: ${prediction:,.2f}")
    
    # Display features
    st.info(f"Analyzed as Age Group: **{age_grp}** and BMI Category: **{bmi_cat}**")