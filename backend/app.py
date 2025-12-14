from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__)
CORS(app)

# Load XGBoost model
model = joblib.load('xgb_parkinsons_model.pkl')
feature_order = [
    'MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)', 'MDVP:Jitter(%)', 'MDVP:Jitter(Abs)',
    'MDVP:RAP', 'MDVP:PPQ', 'Jitter:DDP', 'MDVP:Shimmer', 'MDVP:Shimmer(dB)',
    'Shimmer:APQ3', 'Shimmer:APQ5', 'MDVP:APQ', 'Shimmer:DDA', 'NHR', 'HNR',
    'RPDE', 'DFA', 'spread1', 'spread2', 'D2', 'PPE'
]

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    features = [data.get(f, 0) for f in feature_order]
    features = np.array(features).reshape(1, -1)
    pred = model.predict(features)[0]
    proba = model.predict_proba(features)[0][1]
    return jsonify({'prediction': int(pred), 'confidence': float(proba)})

# Dummy endpoint for Result Page
@app.route('/get-result', methods=['GET'])
def get_result():
    result = {
        "voice_percentage": 75,
        "handwriting_percentage": 65,
        "keystroke_percentage": 70,
        "final_prediction": "High chance - please consult a doctor"
    }
    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=True)
