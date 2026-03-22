from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd
import os

app = Flask(__name__, static_folder='../frontend', static_url_path='')
CORS(app)

# ── Load artifacts ──────────────────────────────────────────────
ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), 'aqi_model_artifacts')

preprocessor     = joblib.load(os.path.join(ARTIFACTS_DIR, 'preprocessor.pkl'))
classifier       = joblib.load(os.path.join(ARTIFACTS_DIR, 'aqi_classifier.pkl'))
label_encoder    = joblib.load(os.path.join(ARTIFACTS_DIR, 'label_encoder.pkl'))
selected_features = joblib.load(os.path.join(ARTIFACTS_DIR, 'selected_features.pkl'))
selected_idx     = joblib.load(os.path.join(ARTIFACTS_DIR, 'selected_idx.pkl'))

ALL_FEATURES = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'Benzene', 'Toluene']

# AQI category metadata
CATEGORY_META = {
    'Good':          {'color': '#22c55e', 'icon': '😊', 'advice': 'Air quality is satisfactory. Enjoy outdoor activities!'},
    'Satisfactory':  {'color': '#84cc16', 'icon': '🙂', 'advice': 'Air quality is acceptable. Sensitive individuals should limit prolonged outdoor exertion.'},
    'Moderate':      {'color': '#eab308', 'icon': '😐', 'advice': 'Sensitive groups may experience health effects. Reduce prolonged outdoor activity.'},
    'Poor':          {'color': '#f97316', 'icon': '😷', 'advice': 'Everyone may begin to experience health effects. Avoid prolonged outdoor exertion.'},
    'Very Poor':     {'color': '#ef4444', 'icon': '🤒', 'advice': 'Health alert: serious effects for everyone. Stay indoors and keep windows closed.'},
    'Severe':        {'color': '#7c3aed', 'icon': '☠️',  'advice': 'Emergency conditions. Entire population is likely to be affected. Avoid all outdoor activity.'},
}

# ── Routes ───────────────────────────────────────────────────────
@app.route('/')
def index():
    return send_from_directory('../frontend', 'index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No input data provided'}), 400

        # Validate all features present
        missing = [f for f in ALL_FEATURES if f not in data]
        if missing:
            return jsonify({'error': f'Missing features: {missing}'}), 400

        # Build DataFrame → preprocess → select features
        input_df   = pd.DataFrame([data])[ALL_FEATURES]
        input_proc = preprocessor.transform(input_df)
        input_sel  = input_proc[:, selected_idx]

        # Predict
        pred_enc   = classifier.predict(input_sel)[0]
        pred_label = label_encoder.inverse_transform([pred_enc])[0]
        pred_proba = classifier.predict_proba(input_sel)[0]

        # Build probabilities dict
        proba_dict = {
            cls: round(float(prob), 4)
            for cls, prob in zip(label_encoder.classes_, pred_proba)
        }

        meta = CATEGORY_META.get(pred_label, {})

        return jsonify({
            'category':    pred_label,
            'color':       meta.get('color', '#6b7280'),
            'icon':        meta.get('icon', '🌫️'),
            'advice':      meta.get('advice', ''),
            'probabilities': proba_dict,
            'confidence':  round(float(max(pred_proba)) * 100, 1),
            'selected_features': selected_features,
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'model': 'AQI Classifier', 'features': ALL_FEATURES})


if __name__ == '__main__':
    app.run(debug=True, port=5000)