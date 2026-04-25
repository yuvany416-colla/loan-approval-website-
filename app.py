import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load('logistic_regression_model.pkl')

def main():
    st.title("💳 Fraud Detection App")

    st.sidebar.title("User Input")

    # Inputs with realistic defaults
    distance_from_home = st.number_input(
        "Distance from Home (km)", min_value=0.0, max_value=20000.0, value=5.0
    )

    distance_from_last_transaction = st.number_input(
        "Distance from Last Transaction (km)", min_value=0.0, max_value=20000.0, value=2.0
    )

    ratio_to_median_purchase_price = st.number_input(
        "Ratio to Median Purchase Price", min_value=0.0, max_value=300.0, value=1.2
    )

    repeat_retailer = st.selectbox("Repeat Retailer", [0, 1])
    used_chip = st.selectbox("Used Chip", [0, 1])
    used_pin_number = st.selectbox("Used PIN Number", [0, 1])
    online_order = st.selectbox("Online Order", [0, 1])

    if st.button("Predict"):
        # Create dataframe in SAME ORDER as training
        input_df = pd.DataFrame([[
            distance_from_home,
            distance_from_last_transaction,
            ratio_to_median_purchase_price,
            repeat_retailer,
            used_chip,
            used_pin_number,
            online_order
        ]], columns=[
            "distance_from_home",
            "distance_from_last_transaction",
            "ratio_to_median_purchase_price",
            "repeat_retailer",
            "used_chip",
            "used_pin_number",
            "online_order"
        ])

        # Prediction
        prediction = model.predict(input_df)[0]
        prob = model.predict_proba(input_df)[0]

        st.subheader("🔍 Result")

        if prediction == 1:
            st.error(f"🚨 Fraudulent Transaction (Risk: {prob[1]*100:.2f}%)")
        else:
            st.success(f"✅ Legitimate Transaction (Risk: {prob[0]*100:.2f}%)")

        # Debug info (optional but useful)
        st.write("Prediction Probabilities:", prob)

if __name__ == "__main__":
    main()