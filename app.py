import streamlit as st
import joblib
import os
import pandas as pd
import sklearn
from train_model import train_and_save_model

st.set_page_config(page_title="House Rental Prediction", page_icon="🏠", layout="centered")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "cities_magicbricks_rental_prices.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")


@st.cache_resource
def load_model_bundle():
    if os.path.exists(MODEL_PATH):
        try:
            bundle = joblib.load(MODEL_PATH)
            # Retrain if saved with a different scikit-learn version to avoid Cython/pickle incompatibilities
            if bundle.get("sklearn_version") == sklearn.__version__:
                return bundle
        except Exception:
            pass

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Training data not found at: {DATA_PATH}")

    return train_and_save_model(data_path=DATA_PATH, model_path=MODEL_PATH, verbose=False)


try:
    bundle = load_model_bundle()
    model = bundle["pipeline"]
    options = bundle["options"]
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.info(
        "Please ensure you run `python train_model.py` inside your project directory first."
    )
    st.stop()

st.title("Indian Cities Rental Price Predictor")
st.write("Enter the property details below to estimate market price")
st.markdown('---')

col1, col2=st.columns(2)
with col1:
    selected_city=st.selectbox("Select City:", options["cities"])
    available_localities=options["city_locality_map"].get(selected_city, [])
    selected_locality=st.selectbox("Select locality:", available_localities)
    selected_furnishing=st.selectbox("Furnishing status:", options["furnishing_types"])
    area=st.number_input("Area (in sq.ft):", min_value=100, max_value=20000, value=1000, step=50)
with col2:
    beds=st.number_input("Bedrooms (BHK):", min_value=1, max_value=10, value=2, step=1)
    bathrooms=st.number_input("Bathrooms:", min_value=1, max_value=10, value=2, step=1)
    balconies=st.number_input("Balconies:", min_value=0, max_value=5, value=1, step=1)
st.markdown("---")

if st.button("Predict Estimated Rent", type="primary"):
    input_data=pd.DataFrame([{"city":selected_city, "locality":selected_locality, "furnishing":selected_furnishing, "area":area, "beds":beds, "bathrooms":bathrooms, "balconies":balconies}])
    prediction=model.predict(input_data)[0]
    st.success(f"Estimated monthly rent: ₹{prediction:,.2f}")
