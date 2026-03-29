import streamlit as st
import pickle
import pandas as pd
import numpy as np
from PIL import Image
import base64
import time

# -------------------------
# Page Config
# -------------------------
st.set_page_config(page_title="BMW Price Predictor", layout="wide", page_icon="🚗")

# -------------------------
# Background & Custom CSS Styling
# -------------------------
def set_bg_and_css(image_file):
    try:
        with open(image_file, "rb") as f:
            encoded = base64.b64encode(f.read()).decode()
            
        custom_css = f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Poppins', sans-serif;
        }}
        .stApp {{
            background-image: url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        
        /* Glassmorphism Title Box */
        .title-box {{
            background: rgba(0, 0, 0, 0.6);
            border-radius: 15px;
            padding: 20px;
            text-align: center;
            box-shadow: 0 4px 30px rgba(0, 0, 0, 0.5);
            backdrop-filter: blur(8px);
            -webkit-backdrop-filter: blur(8px);
            border: 1px solid rgba(255, 255, 255, 0.2);
            margin-bottom: 30px;
            animation: fadeInDown 1s ease-out;
        }}
        
        .title-box h1 {{
            color: #ffffff !important;
            margin: 0;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.8);
            font-weight: 600;
            letter-spacing: 1px;
        }}
        
        .title-box p {{
            color: #e0e0e0;
            font-size: 1.1rem;
            margin-top: 10px;
        }}

        /* Global Text Visibility */
        p, label, .stMarkdown, .stText {{
            color: white !important;
            text-shadow: 1px 1px 3px rgba(0,0,0,0.8);
        }}
        
        /* Enhance Input Widgets Container */
        [data-testid="stForm"] {{
            background: rgba(25, 25, 30, 0.75);
            border-radius: 15px;
            padding: 30px;
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.5);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.1);
            margin-bottom: 20px;
            animation: fadeInUp 1s ease-out;
        }}

        /* Button Styling */
        div.stButton > button {{
            background: linear-gradient(90deg, #1CB5E0 0%, #000851 100%);
            color: white;
            border-radius: 10px;
            border: none;
            padding: 12px 24px;
            font-weight: bold;
            font-size: 18px;
            transition: all 0.3s ease;
            width: 100%;
            box-shadow: 0px 4px 15px rgba(0,0,0,0.4);
        }}
        div.stButton > button:hover {{
            transform: translateY(-2px);
            box-shadow: 0px 8px 20px rgba(28, 181, 224, 0.6);
            color: #f0f0f0;
        }}
        
        /* Result Box Optimization */
        .pred-box {{
            background: linear-gradient(135deg, rgba(28, 181, 224, 0.9), rgba(0, 8, 81, 0.9));
            border-radius: 15px;
            padding: 30px;
            text-align: center;
            animation: scaleIn 0.6s cubic-bezier(0.175, 0.885, 0.32, 1.275);
            box-shadow: 0 10px 40px rgba(0, 0, 0, 0.6);
            color: white;
            margin-top: 20px;
            border: 2px solid rgba(255,255,255,0.2);
        }}
        
        .pred-box h2 {{
            margin: 0;
            font-size: 1.5rem;
            font-weight: 300;
            text-shadow: 1px 1px 2px rgba(0,0,0,0.5);
            color: #e0f7fa !important;
        }}
        
        .pred-box h1 {{
            margin: 10px 0 0 0;
            font-size: 3.5rem;
            font-weight: 600;
            color: #ffffff !important;
            text-shadow: 2px 2px 10px rgba(0,0,0,0.5);
        }}

        /* Animations */
        @keyframes fadeInDown {{
            from {{ opacity: 0; transform: translateY(-30px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        @keyframes fadeInUp {{
            from {{ opacity: 0; transform: translateY(30px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        @keyframes scaleIn {{
            from {{ opacity: 0; transform: scale(0.9); }}
            to {{ opacity: 1; transform: scale(1); }}
        }}
        </style>
        """
        st.markdown(custom_css, unsafe_allow_html=True)
    except FileNotFoundError:
        st.warning("Background image not found.")

set_bg_and_css("background.jpg")

# -------------------------
# Load Model & Logo
# -------------------------
@st.cache_resource
def load_assets():
    model = pickle.load(open("bmw new", "rb"))
    feature_columns = pickle.load(open("features.pkl", "rb"))
    try:
        logo = Image.open("bmwlogo.png")
    except FileNotFoundError:
        logo = None
    return model, feature_columns, logo

model, feature_columns, logo = load_assets()

# -------------------------
# Sidebar Setup (Compact & Clean)
# -------------------------
with st.sidebar:
    if logo:
        st.image(logo, width=150, use_column_width=True)
    st.markdown("<h3 style='text-align: center; color: white;'>Navigation</h3>", unsafe_allow_html=True)
    st.markdown("---")
    st.info("Welcome to the **Luxury BMW Price Estimator**. Fill in the details in the main window to get a real-time AI valuation for your car.")

# -------------------------
# Main UI Layout
# -------------------------
st.markdown(
    """
    <div class="title-box">
        <h1>Luxury BMW Price Estimator</h1>
        <p>AI-Powered Valuation Engine</p>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown("<br>", unsafe_allow_html=True)

# Form Layout using Columns
with st.form("prediction_form"):
    st.markdown("### 🚘 Car Specifications")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        year = st.number_input("Year of Manufacture", min_value=1990, max_value=2025, value=2018, step=1, help="The year the car was built")
        fuel_type = st.selectbox("Fuel Type", ["Petrol", "Diesel", "Hybrid", "Electric", "Other"], help="Select the engine's fuel type")
        
    with col2:
        mileage = st.number_input("Mileage (km)", min_value=0, value=50000, step=1000, help="Total distance driven")
        transmission = st.selectbox("Transmission", ["Manual", "Automatic", "Semi-Auto"], help="Type of transmission")
        
    with col3:
        engine_size = st.number_input("Engine Size (L)", min_value=0.0, value=2.0, step=0.1, help="Engine capacity in liters")
        mpg = st.number_input("MPG (Miles Per Gallon)", min_value=0.0, value=45.0, step=0.5, help="Fuel efficiency")
    
    tax = st.number_input("Annual Road Tax", min_value=0, value=150, step=10)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    submit_button = st.form_submit_button("Predict Price 💡")

# -------------------------
# Prediction Logic
# -------------------------
if submit_button:
    # Adding a slight delay to simulate processing and load dynamic spinner
    with st.spinner("Analyzing market trends and evaluating car features..."):
        time.sleep(1.2)
        
        # Initialize DataFrame with zeros
        input_data = {col: [0] for col in feature_columns}
        input_df = pd.DataFrame(input_data)

        # Numeric values
        if 'year' in input_df.columns: input_df.at[0, 'year'] = year
        if 'mileage' in input_df.columns: input_df.at[0, 'mileage'] = mileage
        if 'engineSize' in input_df.columns: input_df.at[0, 'engineSize'] = engine_size
        if 'mpg' in input_df.columns: input_df.at[0, 'mpg'] = mpg
        if 'tax' in input_df.columns: input_df.at[0, 'tax'] = tax

        # Categorical encoding: Fuel Type
        fuel_col = f"fuelType_{fuel_type}"
        if fuel_col in input_df.columns: input_df.at[0, fuel_col] = 1
            
        # Categorical encoding: Transmission
        trans_col = f"transmission_{transmission}"
        if trans_col in input_df.columns: input_df.at[0, trans_col] = 1

        # Calculate Derived Feature: Engine Size Category
        if engine_size <= 1.2:
            eng_cat = "engineSizeCat_Small Eng:<=1.2L"
        elif 1.3 <= engine_size <= 1.8:
            eng_cat = "engineSizeCat_Medium Eng: 1,3L to 1.8L"
        elif 1.9 <= engine_size <= 2.5:
            eng_cat = "engineSizeCat_Large Engine: 1.9L to 2.5L"
        else:
            eng_cat = "engineSizeCat_Luxary: >=3.0L"
            
        if eng_cat in input_df.columns:
            input_df.at[0, eng_cat] = 1
            
        # Calculate Derived Feature: Tax Category
        if tax == 0:
            tax_cat = "tax_Cat_No Tax"
        elif tax < 100:
            tax_cat = "tax_Cat_Low Tax"
        elif 100 <= tax < 150:
            tax_cat = "tax_Cat_Medium Tax"
        elif 150 <= tax < 200:
            tax_cat = "tax_Cat_High Tax"
        else:
            tax_cat = "tax_Cat_Very High Tax"
            
        if tax_cat in input_df.columns:
            input_df.at[0, tax_cat] = 1
            
        # Calculate Derived Feature: MPG Category
        if mpg <= 20:
            mpg_cat = "mpg_cat_Low efficency:<=20 mpg"
        elif 21 <= mpg <= 40:
            mpg_cat = "mpg_cat_Average Efficiency: 21 to 40 mpg"
        elif 41 <= mpg <= 60:
            mpg_cat = "mpg_cat_Good Efficiency: 41 to 60 mpg"
        else:
            mpg_cat = "mpg_cat_Excellent efficiency: >60 mpg"
            
        if mpg_cat in input_df.columns:
            input_df.at[0, mpg_cat] = 1

        try:
            prediction = model.predict(input_df)
            price = max(0, prediction[0]) # Avoid negative prices
            
            # Show animated result box
            st.markdown(
                f"""
                <div class="pred-box">
                    <h2>Estimated Market Value</h2>
                    <h1>₹ {{price:,.2f}}</h1>
                </div>
                """.format(price=price),
                unsafe_allow_html=True
            )
            st.balloons() # Added celebration effect for dynamic feel

        except Exception as e:
            st.error(f"Error making prediction: {e}")
