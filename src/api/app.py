from flask import Flask, request, jsonify
import os, tempfile

from src.features import extract_feature_vector
from src.models.classical import load_model
from src.fuzzy_logic import fuzzy_score, fused_decision

app = Flask(__name__)

MODEL_PATH = 'models/rf_joblib.pkl'
model = load_model(MODEL_PATH)

@app.route('/predict', methods=['POST'])
def predict():
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file sent'}), 400

    f = request.files['audio']
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
    f.save(tmp.name)

    try:
        feat = extract_feature_vector(tmp.name)
        prob = float(model.predict_proba(feat.reshape(1, -1))[0, 1])

        # TEMP values until jitter/shimmer/HNR extraction added
        jitter_v = 0.006
        shimmer_v = 0.05
        hnr_v = 20.0

        fuzzy_val = fuzzy_score(jitter_v, shimmer_v, hnr_v)
        final = fused_decision(prob, jitter_v, shimmer_v, hnr_v)

        return jsonify({
            'ml_probability': prob,
            'fuzzy_component': fuzzy_val,
            'final_score': final
        })

    finally:
        os.unlink(tmp.name)

@app.route('/health')
def health():
    return jsonify({"status": "ok"})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000)
