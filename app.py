from flask import Flask, request, jsonify
import numpy as np
import joblib

app = Flask(__name__)

# load model + scaler
model = joblib.load("age_model.pkl")
scaler = joblib.load("scaler.pkl")

@app.route("/", methods=["GET"])
def home():
    return "Age Prediction API is running"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json.get("features")

        if data is None:
            return jsonify({"error": "No features provided"}), 400

        data = np.array(data)

        # SINGLE or MULTIPLE input handling
        if data.ndim == 1:
            data = data.reshape(1, -1)

        # scale + predict
        data = scaler.transform(data)
        predictions = model.predict(data)

        return jsonify({
            "predictions": predictions.tolist()
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# IMPORTANT: Render uses gunicorn, so app.run is NOT needed
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
