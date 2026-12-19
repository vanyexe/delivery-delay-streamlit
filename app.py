import streamlit as st
import joblib
import pandas as pd

model = joblib.load("ecommerce_delivery.pkl")

st.title("E-Commerce Delivery Delay Checker")
st.write("Check whether an order will be delivered on time or delayed")

st.header("Order Details")

product_category = st.selectbox(
    "Product Category",
    ["Apparel", "Electronics", "Home_Kitchen", "Beauty_Personal_Care", "Groceries_FMCG", "Sports_Fitness", "Books_Stationery"],
)
order_value = st.number_input("Order Value (INR)", min_value=0.0, max_value=100000.0, value=2500.0)
payment_method = st.selectbox(
    "Payment Method", ["UPI", "Credit_Card", "COD", "Debit_Card", "Net_Banking"]
)
order_priority = st.selectbox(
    "Order Priority", ["Standard", "Express", "Economy", "Same_Day"]
)
customer_type = st.selectbox(
    "Customer Type", ["Returning", "New", "VIP_Member"]
)
shipping_method = st.selectbox(
    "Shipping Method", ["Surface", "Air", "Express_Courier", "Hyperlocal"]
)
delivery_partner = st.selectbox(
    "Delivery Partner", ["Delhivery", "BlueDart", "Ecom_Express", "DTDC", "Shadowfax", "XpressBees"]
)
distance = st.number_input("Distance (KM)", min_value=0.0, max_value=3000.0, value=100.0)
warehouse_hours = st.number_input("Warehouse Processing Hours", min_value=0.0, max_value=120.0, value=12.0)
transit_hours = st.number_input("Estimated Transit Hours", min_value=0.0, max_value=150.0, value=10.0)
package_weight = st.number_input("Package Weight (KG)", min_value=0.0, max_value=50.0, value=1.5)
route_complexity = st.selectbox(
    "Delivery Route Complexity", ["Low", "Medium", "High", "Very_High"]
)
weather = st.selectbox(
    "Weather Condition", ["Clear", "Cloudy", "Light_Rain", "Heavy_Rain", "Fog", "Storm"]
)
traffic = st.selectbox(
    "Traffic Level", ["Low", "Moderate", "High", "Severe"]
)
public_holiday = st.selectbox("Public Holiday (0 = No, 1 = Yes)", [0, 1])
day_of_week = st.selectbox(
    "Day Of Week", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
)
area_type = st.selectbox(
    "Delivery Area Type", ["Metro", "Urban", "Suburban", "Tier2_Tier3", "Remote"]
)
partner_workload = st.number_input("Delivery Partner Workload (0 to 1)", min_value=0.0, max_value=1.0, value=0.6)

if st.button("Check Delivery"):
    data = pd.DataFrame([{
        "Product_Category": product_category,
        "Order_Value_INR": order_value,
        "Payment_Method": payment_method,
        "Order_Priority": order_priority,
        "Customer_Type": customer_type,
        "Shipping_Method": shipping_method,
        "Delivery_Partner": delivery_partner,
        "Distance_KM": distance,
        "Warehouse_Processing_Hours": warehouse_hours,
        "Estimated_Transit_Hours": transit_hours,
        "Package_Weight_KG": package_weight,
        "Delivery_Route_Complexity": route_complexity,
        "Weather_Condition": weather,
        "Traffic_Level": traffic,
        "Public_Holiday": public_holiday,
        "Day_Of_Week": day_of_week,
        "Delivery_Area_Type": area_type,
        "Delivery_Partner_Workload": partner_workload,
    }])

    prediction = model.predict(data)[0]

    if prediction == 1:
        st.write("Delivery Delayed")
    else:
        st.write("Delivery On Time")
