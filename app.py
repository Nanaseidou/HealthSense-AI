"""
MULTI-DISEASE PREDICTION WEB APPLICATION
A comprehensive Flask web app for predicting Heart Disease, Diabetes, and Stroke risk
"""

from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os

# Initialize Flask app
app = Flask(__name__, template_folder="templates")
app.config['TEMPLATES_AUTO_RELOAD'] = True

# Load all trained models and scalers
models = {}
scalers = {}

try:
    # Heart Disease Model
    models["heart"] = joblib.load("disease_model.pkl")
    scalers["heart"] = joblib.load("scaler.pkl")

    # Diabetes Model
    models["diabetes"] = joblib.load("diabetes_model.pkl")
    scalers["diabetes"] = joblib.load("diabetes_scaler.pkl")

    # Stroke Model
    models["stroke"] = joblib.load("stroke_model.pkl")
    scalers["stroke"] = joblib.load("stroke_scaler.pkl")

    print("✓ All models and scalers loaded successfully!")
    print("✓ Available diseases: Heart Disease, Diabetes, Stroke")

except FileNotFoundError as e:
    print(f"✗ ERROR: Could not find model files: {e}")
    print("Please ensure all model files are present in the deployment.")
    # Don't exit in production - let the app start without models
    print("⚠️  App will start without models - predictions will fail")
except Exception as e:
    print(f"✗ ERROR: Failed to load models: {e}")
    print("⚠️  App will start without models - predictions will fail")

# Feature configurations for each disease
DISEASE_CONFIGS = {
    "heart": {
        "name": "Heart Disease",
        "features": ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
                    "thalach", "exang", "oldpeak", "slope", "ca", "thal"],
        "description": "Predicts risk of heart disease based on medical indicators"
    },
    "diabetes": {
        "name": "Diabetes",
        "features": ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
                    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"],
        "description": "Predicts risk of diabetes based on health measurements"
    },
    "stroke": {
        "name": "Stroke",
        "features": ["gender", "age", "hypertension", "heart_disease", "ever_married",
                    "work_type", "Residence_type", "avg_glucose_level", "bmi", "smoking_status"],
        "description": "Predicts risk of stroke based on lifestyle and health factors"
    }
}

@app.route("/")
@app.route("/index")
@app.route("/home")
def home():
    """Render the home page with disease selection"""
    try:
        return render_template("index.html", diseases=DISEASE_CONFIGS)
    except Exception as e:
        return ("HealthSense AI is running, but the template could not be rendered: "
                f"{str(e)}"), 500

@app.route("/health")
def health():
    return jsonify({"status": "ok", "app": "HealthSense AI"})

@app.route("/predict/<disease_type>", methods=["POST"])
def predict(disease_type):
    """Handle prediction requests for specific disease"""
    if disease_type not in models:
        return jsonify({"error": f"Unknown disease type: {disease_type}"}), 400

    if not models[disease_type]:
        return jsonify({"error": "Model not loaded. Please check deployment configuration."}), 503

    try:
        # Get the JSON data from the request
        data = request.get_json()
        config = DISEASE_CONFIGS[disease_type]

        # Extract features in the correct order
        features = []
        for feature in config["features"]:
            if feature not in data:
                return jsonify({"error": f"Missing feature: {feature}"}), 400
            try:
                value = float(data[feature])
                features.append(value)
            except ValueError:
                return jsonify({"error": f"Invalid value for {feature}"}), 400

        # Convert to numpy array and reshape
        features_array = np.array(features).reshape(1, -1)

        # Scale the features using the appropriate scaler
        features_scaled = scalers[disease_type].transform(features_array)

        # Make prediction
        prediction = models[disease_type].predict(features_scaled)[0]
        probability = models[disease_type].predict_proba(features_scaled)[0]

        # Return the result
        return jsonify({
            "disease": config["name"],
            "prediction": int(prediction),
            "probability_class_0": float(probability[0]),  # Healthy/Negative
            "probability_class_1": float(probability[1]),  # Disease/Positive
            "risk_level": get_risk_level(disease_type, prediction, probability),
            "confidence": get_confidence_level(probability)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

def get_risk_level(disease_type, prediction, probability):
    """Determine risk level based on prediction and probability"""
    max_prob = max(probability)

    if disease_type == "stroke":
        # Stroke has very imbalanced data, so we use different thresholds
        if prediction == 0:
            return "Low Risk" if max_prob > 0.8 else "Very Low Risk"
        else:
            return "High Risk" if max_prob > 0.6 else "Moderate Risk"
    else:
        # For heart disease and diabetes
        if prediction == 0:
            if max_prob > 0.9:
                return "Low Risk (High Confidence)"
            elif max_prob > 0.7:
                return "Low Risk"
            else:
                return "Low Risk"
        else:
            if max_prob > 0.9:
                return "High Risk (High Confidence)"
            elif max_prob > 0.7:
                return "High Risk"
            else:
                return "Moderate Risk"

def get_confidence_level(probability):
    """Get confidence level description"""
    max_prob = max(probability)
    if max_prob > 0.9:
        return "Very High Confidence"
    elif max_prob > 0.8:
        return "High Confidence"
    elif max_prob > 0.7:
        return "Moderate Confidence"
    else:
        return "Low Confidence"

@app.route("/about")
def about():
    """Display information about all models"""
    return jsonify({
        "title": "Multi-Disease Prediction System",
        "description": "Comprehensive health risk assessment for Heart Disease, Diabetes, and Stroke",
        "models": {
            disease: {
                "name": config["name"],
                "features": config["features"],
                "description": config["description"]
            } for disease, config in DISEASE_CONFIGS.items()
        },
        "version": "2.0",
        "last_updated": "2026-04-22"
    })

@app.errorhandler(404)
def page_not_found(error):
    """Fallback route for missing pages."""
    return render_template("index.html", diseases=DISEASE_CONFIGS), 200

@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error", "details": str(error)}), 500

if __name__ == "__main__":

    print("=" * 70)
    print("🏥 MULTI-DISEASE PREDICTION WEB APPLICATION")
    print("=" * 70)
    print("Available Diseases:")
    for disease, config in DISEASE_CONFIGS.items():
        print(f"  • {config['name']}")
    print("")
    print("🌐 Open your browser and go to: http://localhost:5000")
    print("❌ Press Ctrl+C to stop the server")
    print("=" * 70)


    import os
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)