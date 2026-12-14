import streamlit as st
import pandas as pd
import joblib

# 1. Load Model
model = joblib.load("house_model.pkl")

# 2. Page Settings
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠"
)

# 3. Main Title
st.title("🏠 منظومة التنبؤ بأسعار المنازل")

st.write("أدخل مواصفات المنزل للحصول على السعر المتوقع.")

# 4. House Information

area = st.number_input(
    "مساحة المنزل (متر مربع)",
    min_value=1,
    value=180
)

rooms = st.number_input(
    "عدد الغرف",
    min_value=1,
    value=4
)

bathrooms = st.number_input(
    "عدد الحمامات",
    min_value=1,
    value=2
)

age = st.number_input(
    "عمر المنزل بالسنوات",
    min_value=0,
    value=4
)

# 5. Prediction Button

if st.button("توقع سعر المنزل"):

    new_house = pd.DataFrame(
        [[area, rooms, bathrooms, age]],
        columns=["Area", "Rooms", "Bathrooms", "Age"]
    )

    prediction = model.predict(new_house)

    st.success("تم التنبؤ بسعر المنزل بنجاح!")

    st.subheader("السعر المتوقع")

    st.write(f"{prediction[0]:,.2f} دينار ليبي")