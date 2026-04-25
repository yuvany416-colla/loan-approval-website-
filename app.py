from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'model_artifacts')

def load_artifacts():
    artifacts = {}
    try:
        with open(os.path.join(MODEL_DIR, 'best_model.pkl'), 'rb') as f:
            artifacts['model'] = pickle.load(f)
        with open(os.path.join(MODEL_DIR, 'label_encoders.pkl'), 'rb') as f:
            artifacts['label_encoders'] = pickle.load(f)
        with open(os.path.join(MODEL_DIR, 'scaler.pkl'), 'rb') as f:
            artifacts['scaler'] = pickle.load(f)
        with open(os.path.join(MODEL_DIR, 'metadata.pkl'), 'rb') as f:
            artifacts['metadata'] = pickle.load(f)
        print("All artifacts loaded successfully.")
        print("Model:", type(artifacts['model']).__name__)
        print("Feature cols:", artifacts['metadata'].get('feature_cols'))
        print("Scale cols:", artifacts['metadata'].get('scale_cols'))
        print("Encode cols:", artifacts['metadata'].get('encode_cols'))
    except Exception as e:
        print(f"Error loading artifacts: {e}")
    return artifacts

artifacts = load_artifacts()

def preprocess_input(data):
    meta = artifacts['metadata']
    encoders = artifacts['label_encoders']
    scaler = artifacts['scaler']

    feature_cols = meta.get('feature_cols', [
        'Gender', 'Married', 'Dependents', 'Education', 'Self_Employed',
        'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount',
        'Loan_Amount_Term', 'Credit_History', 'Property_Area'
    ])
    encode_cols = meta.get('encode_cols', [
        'Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area'
    ])
    scale_cols = meta.get('scale_cols', [
        'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term'
    ])

    # Build raw row as a single-row DataFrame with correct column names
    row = {
        'Gender':            data.get('gender', 'Male'),
        'Married':           data.get('married', 'No'),
        'Dependents':        str(data.get('dependents', '0')),
        'Education':         data.get('education', 'Graduate'),
        'Self_Employed':     data.get('self_employed', 'No'),
        'ApplicantIncome':   float(data.get('applicant_income', 0)),
        'CoapplicantIncome': float(data.get('coapplicant_income', 0)),
        'LoanAmount':        float(data.get('loan_amount', 0)),
        'Loan_Amount_Term':  float(data.get('loan_term', 360)),
        'Credit_History':    float(data.get('credit_history', 1)),
        'Property_Area':     data.get('property_area', 'Urban'),
    }

    df = pd.DataFrame([row], columns=feature_cols)

    # Label encode categorical columns using saved encoders
    for col in encode_cols:
        if col in encoders and col in df.columns:
            le = encoders[col]
            val = str(df.at[0, col])
            if val in le.classes_:
                df[col] = le.transform([val])
            else:
                # Fallback: use most frequent class (index 0)
                df[col] = le.transform([le.classes_[0]])

    # Apply log1p transform to skewed financial columns before scaling
    log_cols = meta.get('log_cols', ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount'])
    for col in log_cols:
        if col in df.columns:
            df[col] = np.log1p(df[col].astype(float))

    # Scale numeric columns — pass DataFrame slice so feature names are preserved
    df[scale_cols] = scaler.transform(df[scale_cols])

    return df

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict')
def predict_page():
    return render_template('predict.html')

@app.route('/dashboard')
def dashboard():
    meta = artifacts.get('metadata', {})
    metrics = meta.get('metrics', {})
    model_name = meta.get('best_model_name', 'Unknown')
    return render_template('dashboard.html', metrics=metrics, model_name=model_name)

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No input data provided'}), 400

        df = preprocess_input(data)
        model = artifacts['model']

        prediction = int(model.predict(df)[0])
        proba = model.predict_proba(df)[0]  # [prob_N, prob_Y]

        # Determine label
        label_encoder = artifacts['label_encoders'].get('Loan_Status')
        if label_encoder:
            label = str(label_encoder.inverse_transform([prediction])[0])
        else:
            # Fallback: check classes order
            classes = model.classes_
            label = str(classes[prediction]) if hasattr(model, 'classes_') else ('Y' if prediction == 1 else 'N')

        approved = (label == 'Y' or label == '1')

        # proba index 0 = class 0, index 1 = class 1
        # class 0 is typically 'N', class 1 is 'Y' after label encoding
        if len(proba) == 2:
            approve_prob = round(float(proba[1]) * 100, 2)
            reject_prob  = round(float(proba[0]) * 100, 2)
        else:
            approve_prob = round(float(proba[0]) * 100, 2) if approved else 0.0
            reject_prob  = 100.0 - approve_prob

        confidence = approve_prob if approved else reject_prob

        return jsonify({
            'prediction':        label,
            'approved':          approved,
            'confidence':        round(confidence, 2),
            'approve_probability': approve_prob,
            'reject_probability':  reject_prob,
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/model-info')
def model_info():
    meta = artifacts.get('metadata', {})
    return jsonify({
        'model_name': meta.get('best_model_name', 'Unknown'),
        'metrics':    meta.get('metrics', {}),
        'features':   meta.get('feature_cols', [])
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
