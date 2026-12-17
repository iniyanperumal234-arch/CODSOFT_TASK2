from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "fraud_model.joblib"
st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")
st.title("💳 Credit Card Fraud Detection")
st.write("Estimate whether a transaction may be fraudulent using transaction amount, merchant and context features.")
if not MODEL_PATH.exists():
    st.warning("The trained model is not present yet. Run `python train.py` from this project folder.")
    st.stop()

@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)

bundle = load_bundle()
model = bundle["model"]
st.subheader("Transaction details")
with st.form("fraud_form"):
    a, b, c = st.columns(3)
    with a:
        amount = st.number_input("Transaction amount ($)", min_value=0.0, value=75.0, step=1.0)
        city_pop = st.number_input("Customer city population", min_value=0, value=50000, step=1000)
        age = st.number_input("Customer age", min_value=18, max_value=100, value=35)
        hour = st.slider("Transaction hour", 0, 23, 12)
    with b:
        day = st.selectbox("Day of week", list(range(7)), format_func=lambda x: ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"][x])
        month = st.slider("Month", 1, 12, 6)
        distance = st.number_input("Customer-to-merchant distance (km)", min_value=0.0, value=10.0)
        gender = st.selectbox("Gender", ["F", "M", "Unknown"])
    with c:
        category = st.selectbox("Transaction category", [
            "misc_net"," grocery_pos","entertainment","gas_transport","misc_pos",
            "grocery_net","shopping_net","shopping_pos","food_dining","personal_care",
            "health_fitness","travel","kids_pets","home"
        ])
        state = st.text_input("State code (e.g. CA, NY, TX)", value="CA").strip().upper()
        merchant = st.text_input("Merchant", value="fraud_example_merchant")
        job = st.text_input("Customer job", value="Other")
    submit = st.form_submit_button("Analyze transaction", type="primary")
if submit:
    row = pd.DataFrame([{
        "amt": amount, "city_pop": city_pop, "trans_hour": hour,
        "trans_dayofweek": day, "trans_month": month, "customer_age": age,
        "customer_merchant_distance_km": distance, "merchant": merchant,
        "category": category.strip(), "gender": gender, "state": state or "Unknown",
        "job": job or "Unknown"
    }])
    probability = float(model.predict_proba(row)[0, 1])
    threshold = st.slider("Alert threshold", 0.05, 0.95, float(bundle.get("threshold", 0.5)), 0.05)
    st.metric("Estimated fraud probability", f"{probability:.2%}")
    if probability >= threshold:
        st.error("Potential fraud: send this transaction for manual review.")
    else:
        st.success("Lower estimated fraud risk at the selected threshold.")
    st.caption("This is a screening model, not a payment authorization system. Verify unusual transactions independently.")
