import joblib
import pandas as pd
import streamlit as st

# -------------------------------
# Load Model and Pipeline
# -------------------------------
MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"

st.set_page_config(page_title="California Housing Price Predictor 🏡", page_icon="🏠", layout="centered")

st.title("🏡 California Housing Price Predictor")
st.write("Enter the details below to predict the **median house value** using a trained Random Forest model.")

# Load model & pipeline
model = joblib.load(MODEL_FILE)
pipeline = joblib.load(PIPELINE_FILE)

# -------------------------------
# User Input Section
# -------------------------------
st.header("🔧 Enter Housing Details")

col1, col2 = st.columns(2)

with col1:
    longitude = st.number_input("🌎 Longitude", step=0.01)
    latitude = st.number_input("🌎 Latitude", step=0.01)
    housing_median_age = st.number_input("🏘 Median Age", step=1, min_value=0)
    total_rooms = st.number_input("🛏 Total Rooms", step=1, min_value=0)
    total_bedrooms = st.number_input("🛏 Total Bedrooms", step=1, min_value=0)

with col2:
    population = st.number_input("👥 Population", step=1, min_value=0)
    households = st.number_input("🏠 Households", step=1, min_value=0)
    median_income = st.number_input("💰 Median Income", step=0.01, min_value=0.0)
    ocean_proximity = st.selectbox("🌊 Ocean Proximity", ["<1H OCEAN","INLAND","ISLAND","NEAR BAY","NEAR OCEAN"])

# -------------------------------
# Prediction Button
# -------------------------------
if st.button("🚀 Predict Price"):
    # Prepare input DataFrame
    input_df = pd.DataFrame([{
        "longitude": longitude,
        "latitude": latitude,
        "housing_median_age": housing_median_age,
        "total_rooms": total_rooms,
        "total_bedrooms": total_bedrooms,
        "population": population,
        "households": households,
        "median_income": median_income,
        "ocean_proximity": ocean_proximity
    }])

    # Transform and predict
    prepared_data = pipeline.transform(input_df)
    prediction = model.predict(prepared_data)[0]

    st.success(f"🏠 **Predicted Median House Value:** ${prediction:,.2f}")
    st.balloons()

# Footer
st.markdown("---")
st.caption("📊 Built with Streamlit | ML Pipeline + RandomForestRegressor")
