import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load the preprocessor and model
preprocessor = joblib.load('./models/preprocessor.pkl')
model = joblib.load('./models/best_model_xgboost.pkl')
st.title("Nigerian House Price Prediction")

# Function to preprocess input data
def preprocess_input(data):
    df = pd.DataFrame([data])
    processed_data = preprocessor.transform(df)
    return processed_data

# Input fields for user to enter house features
bedrooms = st.number_input("Number of Bedrooms", min_value=1, max_value=10, step=1)
bathrooms = st.number_input("Number of Bathrooms", min_value=1, max_value=10, step=1)
toilets = st.number_input("Number of Toilets", min_value=1, max_value=10, step=1)
parking_space = st.number_input("Number of Parking Spaces", min_value=0, max_value=10, step=1)
title = st.text_input("Title")
town = st.text_input("Town")
state = st.text_input("State")

if st.button("Predict Price"):
    input_data = {
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'toilets': toilets,
        'parking_space': parking_space,
        'title': title,
        'town': town,
        'state': state
    }
    
    # Preprocess the input data
    processed_data = preprocess_input(input_data)
    
    # Make prediction
    log_price_pred = model.predict(processed_data)
    price_pred = np.expm1(log_price_pred)  # Inverse log transform
    
    st.success(f"Predicted House Price: ₦{price_pred[0]:,.2f}")
    st.balloons()
    st.write("Thank you for using the Nigerian House Price Prediction app!")