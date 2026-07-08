import streamlit as st
import pandas as pd
import pickle

# Load model
model = pickle.load(open("restaurant_rating_model.pkl", "rb"))

# Load encoders
city_encoder = pickle.load(open("city_encoder.pkl", "rb"))
cuisine_encoder = pickle.load(open("cuisine_encoder.pkl", "rb"))

st.set_page_config(page_title="Restaurant Rating Prediction", layout="centered")

st.title("🍽 Restaurant Rating Prediction")

st.write("Enter Restaurant Details")

city = st.selectbox("City", city_encoder.classes_)

cuisine = st.selectbox("Cuisine", cuisine_encoder.classes_)

average_cost = st.number_input(
    "Average Cost",
    min_value=0,
    value=500
)

monthly_customers = st.number_input(
    "Monthly Customers",
    min_value=0,
    value=1000
)

monthly_orders = st.number_input(
    "Monthly Orders",
    min_value=0,
    value=500
)

avg_delivery_time = st.number_input(
    "Average Delivery Time",
    min_value=0,
    value=30
)

online_delivery = st.selectbox(
    "Online Delivery",
    ["No", "Yes"]
)

if st.button("Predict Rating"):

    city = city_encoder.transform([city])[0]
    cuisine = cuisine_encoder.transform([cuisine])[0]

    delivery = 1 if online_delivery == "Yes" else 0

    input_data = pd.DataFrame({
        "City":[city],
        "Cuisine":[cuisine],
        "Average_Cost":[average_cost],
        "Monthly_Customers":[monthly_customers],
        "Monthly_Orders":[monthly_orders],
        "Avg_Delivery_Time":[avg_delivery_time],
        "Online_Delivery":[delivery]
    })

    prediction = model.predict(input_data)

    st.success(f"⭐ Predicted Restaurant Rating : {prediction[0]:.2f}")
