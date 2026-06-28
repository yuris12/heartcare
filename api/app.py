from flask import Flask, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# ==========================
# Load Model Random Forest
# ==========================

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "model",
    "model.pkl"
)

model = joblib.load(MODEL_PATH)

print("Model Random Forest berhasil dimuat!")

# ==========================
# Halaman Utama
# ==========================

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "application": "HeartCare AI",
        "version": "1.0",
        "status": "Running",
        "model": "Random Forest",
        "developer": "Kelompok Capstone Ilmu Komputer"
    })

# ==========================
# Health Check
# ==========================

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "server": "Online",
        "model": "Loaded",
        "api": "Healthy"
    })

# ==========================
# Prediksi ECG
# ==========================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json()

        features = data["features"]

        features = np.array(features).reshape(1, -1)

        prediction = model.predict(features)

        return jsonify({

            "success": True,

            "prediction": int(prediction[0])

        })

    except Exception as e:

        return jsonify({

            "success": False,

            "error": str(e)

        }), 400


# ==========================
# Main
# ==========================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )