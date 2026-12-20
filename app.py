
import os
import math
import logging
import numbers
import joblib
import pandas as pd

from flask import Flask, request, jsonify

# --------------------------------------------------
# APPLICATION CONFIGURATION
# --------------------------------------------------

app = Flask(__name__)

logging.basicConfig(level=logging.INFO)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    PROJECT_DIR,
    "models",
    "rf_reduced_bundle.joblib"
)

# --------------------------------------------------
# LOAD TRAINED MODEL AND PREPROCESSING COMPONENTS
# --------------------------------------------------

loaded_rf_bundle = joblib.load(MODEL_PATH)

model = loaded_rf_bundle["model"]
encoder = loaded_rf_bundle["encoder"]
imputer = loaded_rf_bundle["imputer"]

features = loaded_rf_bundle["features"]
threshold = loaded_rf_bundle["threshold"]

categorical_features = loaded_rf_bundle["categorical_features"]
numerical_features = loaded_rf_bundle["numerical_features"]

# --------------------------------------------------
# INPUT VALIDATION CONFIGURATION
# --------------------------------------------------

allowed_categories = {
    "type": [
        "CASH_OUT",
        "PAYMENT",
        "CASH_IN",
        "TRANSFER",
        "DEBIT"
    ],
    "amount_category": [
        "Very Low",
        "Low",
        "Medium",
        "High",
        "Very High"
    ],
    "receiver_type": [
        "Customer",
        "Merchant"
    ]
}

non_negative_features = [
    "amount",
    "amount_log",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "sender_prev_hour_tx_count",
    "sender_prev_hour_amount",
    "receiver_prev_hour_tx_count",
    "receiver_prev_hour_amount"
]

integer_features = [
    "simulation_hour",
    "simulation_day",
    "sender_prev_hour_tx_count",
    "receiver_prev_hour_tx_count"
]

# --------------------------------------------------
# TRANSACTION VALIDATION
# --------------------------------------------------

def validate_transaction(transaction):

    missing_features = [
        feature
        for feature in features
        if feature not in transaction
    ]

    if missing_features:
        return {
            "error": "Missing required features",
            "missing_features": missing_features
        }

    for feature, allowed_values in allowed_categories.items():

        if transaction[feature] not in allowed_values:
            return {
                "error": f"Invalid categorical value for {feature}"
            }

    for feature in numerical_features:

        value = transaction[feature]

        if (
            isinstance(value, bool)
            or not isinstance(value, numbers.Real)
            or not math.isfinite(float(value))
        ):
            return {
                "error": f"Invalid numerical value for {feature}"
            }

    for feature in non_negative_features:

        if transaction[feature] < 0:
            return {
                "error": f"{feature} cannot be negative"
            }

    hour = transaction["simulation_hour"]
    day = transaction["simulation_day"]

    if not float(hour).is_integer() or not 0 <= hour <= 23:
        return {
            "error": "simulation_hour must be an integer between 0 and 23"
        }

    if not float(day).is_integer() or not 1 <= day <= 31:
        return {
            "error": "simulation_day must be an integer between 1 and 31"
        }

    for feature in integer_features[2:]:

        if not float(transaction[feature]).is_integer():
            return {
                "error": f"{feature} must be an integer"
            }

    expected_amount_log = math.log1p(transaction["amount"])

    if not math.isclose(
        transaction["amount_log"],
        expected_amount_log,
        rel_tol=1e-5,
        abs_tol=1e-5
    ):
        return {
            "error": "amount_log is inconsistent with amount"
        }

    return None

# --------------------------------------------------
# FRAUD PREDICTION
# --------------------------------------------------

def predict_fraud(transaction):

    input_df = pd.DataFrame(
        [transaction],
        columns=features
    )

    input_df[categorical_features] = encoder.transform(
        input_df[categorical_features].astype(str)
    )

    input_df[numerical_features] = imputer.transform(
        input_df[numerical_features]
    )

    fraud_probability = model.predict_proba(
        input_df[features]
    )[0][1]

    prediction = int(fraud_probability >= threshold)

    return {
        "fraud_probability": round(
            float(fraud_probability), 4
        ),
        "prediction": prediction,
        "risk_level": (
            "High Risk" if prediction == 1 else "Low Risk"
        ),
        "threshold": float(threshold)
    }

# --------------------------------------------------
# API ENDPOINTS
# --------------------------------------------------

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "service": "Banking Fraud Intelligence API",
        "version": "1.0",
        "available_endpoints": {
            "health": "/health",
            "prediction": "/predict"
        }
    }), 200


@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "service": "Banking Fraud Intelligence API",
        "status": "healthy"
    }), 200


@app.route("/predict", methods=["POST"])
def predict():

    if not request.is_json:
        return jsonify({
            "error": "Request must contain JSON data"
        }), 400

    transaction = request.get_json(silent=True)

    if not isinstance(transaction, dict):
        return jsonify({
            "error": "Invalid JSON transaction data"
        }), 400

    validation_error = validate_transaction(transaction)

    if validation_error is not None:
        return jsonify(validation_error), 400

    try:

        result = predict_fraud(transaction)

        return jsonify({
            "status": "success",
            "prediction_result": result
        }), 200

    except Exception:

        app.logger.exception("Fraud prediction failed")

        return jsonify({
            "error": "Internal server error"
        }), 500


# --------------------------------------------------
# LOCAL DEVELOPMENT ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
