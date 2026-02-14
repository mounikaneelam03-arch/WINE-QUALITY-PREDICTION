import streamlit as st
import numpy as np
import pickle

# ------------------ Page Configuration ------------------
st.set_page_config(
    page_title="🍷 Wine Quality Prediction",
    page_icon="🍷",
    layout="wide"
)


page_bg = """
<style>
[data-testid="stAppViewContainer"] {
    background-image: url("https://images.pexels.com/photos/20517275/pexels-photo-20517275.png");
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
}

[data-testid="stSidebar"] {
    background-color: rgba(255, 255, 255, 0.85);
}

[data-testid="stHeader"] {
    background: rgba(0,0,0,0);
}
</style>
"""
st.markdown(page_bg, unsafe_allow_html=True)
# ------------------ Load Model & Scaler ------------------
model = pickle.load(open("finalized_RFmodel.sav", "rb"))
scaler = pickle.load(open("scaler_model.sav", "rb"))

# ------------------ Title ------------------
st.markdown(
    "<h1 style='text-align: center; color: #8B0000;'>🍷 Wine Quality Prediction Dashboard</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<p style='text-align: center;'>Predict wine quality using a Random Forest Machine Learning model</p>",
    unsafe_allow_html=True
)

st.divider()

# ------------------ Sidebar Inputs ------------------
st.sidebar.header("🔧 Input Wine Chemical Properties")

fixed_acidity = st.sidebar.slider("Fixed Acidity", 4.0, 16.0, 7.0)
volatile_acidity = st.sidebar.slider("Volatile Acidity", 0.1, 1.6, 0.5)
citric_acid = st.sidebar.slider("Citric Acid", 0.0, 1.0, 0.3)
residual_sugar = st.sidebar.slider("Residual Sugar", 0.9, 15.5, 2.5)
chlorides = st.sidebar.slider("Chlorides", 0.01, 0.6, 0.08)
free_sulfur_dioxide = st.sidebar.slider("Free Sulfur Dioxide", 1, 72, 15)
total_sulfur_dioxide = st.sidebar.slider("Total Sulfur Dioxide", 6, 289, 46)
density = st.sidebar.slider("Density", 0.9900, 1.0050, 0.9968)
pH = st.sidebar.slider("pH", 2.7, 4.0, 3.3)
sulphates = st.sidebar.slider("Sulphates", 0.3, 2.0, 0.6)
alcohol = st.sidebar.slider("Alcohol (%)", 8.0, 15.0, 10.0)

# ------------------ Prediction ------------------
if st.sidebar.button("🍷 Predict Wine Quality"):
    input_data = np.array([[
        fixed_acidity,
        volatile_acidity,
        citric_acid,
        residual_sugar,
        chlorides,
        free_sulfur_dioxide,
        total_sulfur_dioxide,
        density,
        pH,
        sulphates,
        alcohol
    ]])

    scaled_data = scaler.transform(input_data)
    prediction = int(model.predict(scaled_data)[0])

    # Quality Category
    if prediction <= 4:
        quality_label = "🔴 Low Quality"
    elif prediction <= 6:
        quality_label = "🟡 Medium Quality"
    else:
        quality_label = "🟢 High Quality"

    # ------------------ Output (highlighted) ------------------
    st.success("✅ Prediction Successful!")

    # choose colors based on quality
    if prediction <= 4:
        card_bg = "#ffe6e6"
        text_color = "#b30000"
    elif prediction <= 6:
        card_bg = "#fff8e6"
        text_color = "#b36b00"
    else:
        card_bg = "#e6ffef"
        text_color = "#0b6b3a"

    card_html = f"""
    <div style="display:flex; gap:18px; align-items:center; justify-content:center; margin-top:16px;">
      <div style="background:{card_bg}; padding:18px 24px; border-radius:12px; min-width:240px; text-align:center; box-shadow:0 6px 18px rgba(0,0,0,0.08);">
        <div style="font-size:14px; color:rgba(0,0,0,0.65);">🍷 Predicted Wine Quality</div>
        <div style="font-size:48px; font-weight:800; color:{text_color};">{prediction}</div>
      </div>
      <div style="background:{card_bg}; padding:18px 24px; border-radius:12px; min-width:240px; text-align:center; box-shadow:0 6px 18px rgba(0,0,0,0.08);">
        <div style="font-size:14px; color:rgba(0,0,0,0.65);">🎯 Quality Level</div>
        <div style="font-size:22px; font-weight:700; color:{text_color};">{quality_label}</div>
      </div>
    </div>
    """

    st.markdown(card_html, unsafe_allow_html=True)

    st.info(
        "📌 This prediction is generated using a Random Forest model trained on the Wine Quality dataset."
    )

st.divider()

# ------------------ Footer ------------------
st.markdown(
    "<p style='text-align: center;'>Developed as a Machine Learning Project using Streamlit 🚀</p>",
    unsafe_allow_html=True
)
