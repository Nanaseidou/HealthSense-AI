"""
MULTI-DISEASE PREDICTION WEB APPLICATION
Predicts Heart Disease, Diabetes, and Stroke from patient data
"""

from flask import Flask, request, render_template_string, jsonify
import joblib
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# ============================================
# STEP 1: LOAD ALL THREE MODELS
# ============================================
print("=" * 60)
print("🚀 LOADING DISEASE PREDICTION MODELS")
print("=" * 60)

# Heart Disease Model
print("\n❤️ Loading Heart Disease model...")
try:
    heart_model = joblib.load('disease_model.pkl')
    heart_scaler = joblib.load('scaler.pkl')
    print("   ✓ Heart Disease model loaded")
except:
    print("   ⚠️ Heart Disease model not found")
    heart_model = None
    heart_scaler = None

# Diabetes Model
print("\n🩸 Loading Diabetes model...")
try:
    diabetes_model = joblib.load('diabetes_model.pkl')
    diabetes_scaler = joblib.load('diabetes_scaler.pkl')
    print("   ✓ Diabetes model loaded")
except:
    print("   ⚠️ Diabetes model not found")
    diabetes_model = None
    diabetes_scaler = None

# Stroke Model
print("\n🧠 Loading Stroke model...")
try:
    stroke_model = joblib.load('stroke_model.pkl')
    stroke_scaler = joblib.load('stroke_scaler.pkl')
    stroke_encoders = joblib.load('stroke_label_encoders.pkl')
    print("   ✓ Stroke model loaded")
except:
    print("   ⚠️ Stroke model not found")
    stroke_model = None
    stroke_scaler = None
    stroke_encoders = None

print("\n" + "=" * 60)

app = Flask(__name__)

# ============================================
# HTML TEMPLATE WITH THREE DISEASE FORMS
# ============================================
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Multi-Disease Prediction System</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 1000px;
            margin: 0 auto;
        }
        
        .header {
            text-align: center;
            color: white;
            margin-bottom: 30px;
        }
        
        .header h1 {
            font-size: 36px;
            margin-bottom: 10px;
        }
        
        .header p {
            font-size: 16px;
            opacity: 0.9;
        }
        
        .disease-tabs {
            display: flex;
            gap: 10px;
            margin-bottom: 20px;
            flex-wrap: wrap;
        }
        
        .tab-btn {
            background: rgba(255,255,255,0.2);
            border: none;
            padding: 12px 24px;
            font-size: 16px;
            font-weight: 600;
            border-radius: 10px;
            cursor: pointer;
            color: white;
            transition: all 0.3s;
        }
        
        .tab-btn.active {
            background: white;
            color: #667eea;
        }
        
        .tab-btn:hover {
            background: rgba(255,255,255,0.3);
        }
        
        .form-container {
            background: white;
            border-radius: 20px;
            padding: 30px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            display: none;
        }
        
        .form-container.active {
            display: block;
        }
        
        .form-title {
            font-size: 24px;
            color: #333;
            margin-bottom: 20px;
            padding-bottom: 10px;
            border-bottom: 2px solid #667eea;
        }
        
        .form-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
        }
        
        .form-group {
            margin-bottom: 15px;
        }
        
        .form-group label {
            display: block;
            margin-bottom: 8px;
            font-weight: 600;
            color: #333;
        }
        
        .form-group input, .form-group select {
            width: 100%;
            padding: 12px;
            border: 2px solid #e0e0e0;
            border-radius: 8px;
            font-size: 14px;
            transition: border-color 0.3s;
        }
        
        .form-group input:focus, .form-group select:focus {
            outline: none;
            border-color: #667eea;
        }
        
        .btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 14px 30px;
            font-size: 16px;
            font-weight: 600;
            border-radius: 8px;
            cursor: pointer;
            width: 100%;
            margin-top: 20px;
        }
        
        .btn:hover {
            transform: translateY(-2px);
        }
        
        .result {
            margin-top: 25px;
            padding: 20px;
            border-radius: 12px;
            text-align: center;
            display: none;
        }
        
        .result.high-risk {
            background: #fee2e2;
            border: 2px solid #ef4444;
            display: block;
        }
        
        .result.low-risk {
            background: #dcfce7;
            border: 2px solid #22c55e;
            display: block;
        }
        
        .result.moderate-risk {
            background: #fed7aa;
            border: 2px solid #f97316;
            display: block;
        }
        
        .risk-percentage {
            font-size: 48px;
            font-weight: bold;
            margin: 10px 0;
        }
        
        .disclaimer {
            text-align: center;
            margin-top: 30px;
            padding: 15px;
            background: rgba(255,255,255,0.9);
            border-radius: 10px;
            font-size: 12px;
            color: #666;
        }
        
        @media (max-width: 768px) {
            .form-grid {
                grid-template-columns: 1fr;
            }
            .tab-btn {
                padding: 8px 16px;
                font-size: 14px;
            }
        }
    </style>
    <script>
        function showDisease(disease) {
            // Hide all forms
            document.getElementById('heart-form').classList.remove('active');
            document.getElementById('diabetes-form').classList.remove('active');
            document.getElementById('stroke-form').classList.remove('active');
            
            // Remove active class from all tabs
            document.querySelectorAll('.tab-btn').forEach(btn => {
                btn.classList.remove('active');
            });
            
            // Show selected form
            document.getElementById(disease + '-form').classList.add('active');
            
            // Add active class to clicked tab
            event.target.classList.add('active');
        }
    </script>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🏥 Multi-Disease Prediction System</h1>
            <p>AI-powered risk assessment for Heart Disease, Diabetes, and Stroke</p>
        </div>
        
        <div class="disease-tabs">
            <button class="tab-btn active" onclick="showDisease('heart')">❤️ Heart Disease</button>
            <button class="tab-btn" onclick="showDisease('diabetes')">🩸 Diabetes</button>
            <button class="tab-btn" onclick="showDisease('stroke')">🧠 Stroke</button>
        </div>
        
        <!-- HEART DISEASE FORM -->
        <div id="heart-form" class="form-container active">
            <div class="form-title">❤️ Heart Disease Risk Assessment</div>
            <form method="POST" action="/predict_heart">
                <div class="form-grid">
                    <div class="form-group">
                        <label>Age (years)</label>
                        <input type="number" name="age" required step="1">
                    </div>
                    <div class="form-group">
                        <label>Sex</label>
                        <select name="sex" required>
                            <option value="1">Male</option>
                            <option value="0">Female</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>Resting Blood Pressure</label>
                        <input type="number" name="trestbps" required step="1">
                    </div>
                    <div class="form-group">
                        <label>Cholesterol</label>
                        <input type="number" name="chol" required step="1">
                    </div>
                    <div class="form-group">
                        <label>Fasting Blood Sugar > 120</label>
                        <select name="fbs" required>
                            <option value="1">Yes</option>
                            <option value="0">No</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>Max Heart Rate</label>
                        <input type="number" name="thalach" required step="1">
                    </div>
                    <div class="form-group">
                        <label>Exercise Induced Angina</label>
                        <select name="exang" required>
                            <option value="1">Yes</option>
                            <option value="0">No</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>ST Depression (oldpeak)</label>
                        <input type="number" name="oldpeak" required step="0.1">
                    </div>
                </div>
                <button type="submit" class="btn">🔍 Predict Heart Disease Risk</button>
            </form>
            {% if heart_result %}
            <div class="result {{ heart_risk_class }}">
                <h3>📊 Heart Disease Prediction Result</h3>
                <div class="risk-percentage">{{ heart_risk_percentage }}% Risk</div>
                <p><strong>{{ heart_result }}</strong></p>
            </div>
            {% endif %}
        </div>
        
        <!-- DIABETES FORM -->
        <div id="diabetes-form" class="form-container">
            <div class="form-title">🩸 Diabetes Risk Assessment</div>
            <form method="POST" action="/predict_diabetes">
                <div class="form-grid">
                    <div class="form-group">
                        <label>Number of Pregnancies</label>
                        <input type="number" name="pregnancies" required step="1" min="0">
                    </div>
                    <div class="form-group">
                        <label>Glucose Level</label>
                        <input type="number" name="glucose" required step="1">
                    </div>
                    <div class="form-group">
                        <label>Blood Pressure</label>
                        <input type="number" name="bloodpressure" required step="1">
                    </div>
                    <div class="form-group">
                        <label>Skin Thickness</label>
                        <input type="number" name="skinthickness" required step="1">
                    </div>
                    <div class="form-group">
                        <label>Insulin Level</label>
                        <input type="number" name="insulin" required step="1">
                    </div>
                    <div class="form-group">
                        <label>BMI</label>
                        <input type="number" name="bmi" required step="0.1">
                    </div>
                    <div class="form-group">
                        <label>Diabetes Pedigree Function</label>
                        <input type="number" name="dpf" required step="0.01">
                    </div>
                    <div class="form-group">
                        <label>Age</label>
                        <input type="number" name="age" required step="1">
                    </div>
                </div>
                <button type="submit" class="btn">🔍 Predict Diabetes Risk</button>
            </form>
            {% if diabetes_result %}
            <div class="result {{ diabetes_risk_class }}">
                <h3>📊 Diabetes Prediction Result</h3>
                <div class="risk-percentage">{{ diabetes_risk_percentage }}% Risk</div>
                <p><strong>{{ diabetes_result }}</strong></p>
            </div>
            {% endif %}
        </div>
        
        <!-- STROKE FORM -->
        <div id="stroke-form" class="form-container">
            <div class="form-title">🧠 Stroke Risk Assessment</div>
            <form method="POST" action="/predict_stroke">
                <div class="form-grid">
                    <div class="form-group">
                        <label>Age</label>
                        <input type="number" name="age" required step="1">
                    </div>
                    <div class="form-group">
                        <label>Gender</label>
                        <select name="gender" required>
                            <option value="Female">Female</option>
                            <option value="Male">Male</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>Hypertension</label>
                        <select name="hypertension" required>
                            <option value="0">No</option>
                            <option value="1">Yes</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>Heart Disease</label>
                        <select name="heart_disease" required>
                            <option value="0">No</option>
                            <option value="1">Yes</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>Ever Married</label>
                        <select name="ever_married" required>
                            <option value="Yes">Yes</option>
                            <option value="No">No</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>Work Type</label>
                        <select name="work_type" required>
                            <option value="Private">Private</option>
                            <option value="Self-employed">Self-employed</option>
                            <option value="Govt_job">Govt Job</option>
                            <option value="children">Children</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>Residence Type</label>
                        <select name="residence_type" required>
                            <option value="Urban">Urban</option>
                            <option value="Rural">Rural</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>Average Glucose Level</label>
                        <input type="number" name="avg_glucose_level" required step="0.1">
                    </div>
                    <div class="form-group">
                        <label>BMI</label>
                        <input type="number" name="bmi" required step="0.1">
                    </div>
                    <div class="form-group">
                        <label>Smoking Status</label>
                        <select name="smoking_status" required>
                            <option value="never smoked">Never Smoked</option>
                            <option value="formerly smoked">Formerly Smoked</option>
                            <option value="smokes">Smokes</option>
                            <option value="Unknown">Unknown</option>
                        </select>
                    </div>
                </div>
                <button type="submit" class="btn">🔍 Predict Stroke Risk</button>
            </form>
            {% if stroke_result %}
            <div class="result {{ stroke_risk_class }}">
                <h3>📊 Stroke Prediction Result</h3>
                <div class="risk-percentage">{{ stroke_risk_percentage }}% Risk</div>
                <p><strong>{{ stroke_result }}</strong></p>
            </div>
            {% endif %}
        </div>
        
        <div class="disclaimer">
            <strong>⚠️ Medical Disclaimer:</strong> This tool is for educational and research purposes only. 
            It does not provide medical diagnosis. Always consult qualified healthcare professionals for medical advice.
        </div>
    </div>
</body>
</html>
"""

# ============================================
# ROUTE: HOME PAGE
# ============================================
@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)

# ============================================
# ROUTE: HEART DISEASE PREDICTION
# ============================================
@app.route('/predict