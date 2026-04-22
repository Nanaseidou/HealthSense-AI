"""
STROKE PREDICTION MODEL TRAINING SCRIPT
This script trains a model to predict stroke risk using patient data
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, recall_score, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("🧠 STROKE PREDICTION MODEL TRAINING")
print("=" * 60)

# ============================================
# STEP 1: LOAD THE STROKE DATASET
# ============================================
print("\n📂 Step 1: Loading stroke dataset...")

try:
    df = pd.read_csv('stroke_data.csv')
    print(f"   ✓ Loaded {len(df)} patient records")
    print(f"   ✓ Found {len(df.columns)} features")
except FileNotFoundError:
    print("   ✗ ERROR: Could not find 'stroke_data.csv'")
    print("   Make sure the file is in the same folder as this script")
    exit()

# ============================================
# STEP 2: EXPLORE AND CLEAN THE DATA
# ============================================
print("\n📊 Step 2: Exploring and cleaning data...")

# Check for missing values
print(f"\n   Missing values before cleaning: {df.isnull().sum().sum()}")

# Handle missing BMI values (fill with median)
if 'bmi' in df.columns:
    median_bmi = df['bmi'].median()
    df['bmi'] = df['bmi'].fillna(median_bmi)
    print(f"   ✓ Filled missing BMI with median: {median_bmi:.1f}")

# Handle 'Unknown' in smoking_status (treat as separate category)
if 'smoking_status' in df.columns:
    print(f"   ✓ Smoking status categories: {df['smoking_status'].unique()}")

# Remove rows with invalid data (like age > 100? Keep for now)
print(f"\n   Missing values after cleaning: {df.isnull().sum().sum()}")

# ============================================
# STEP 3: ENCODE CATEGORICAL VARIABLES
# ============================================
print("\n🔄 Step 3: Converting text data to numbers...")

# List of columns that might need encoding
categorical_cols = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']
label_encoders = {}

for col in categorical_cols:
    if col in df.columns:
        le = LabelEncoder()
        df[col] = df[col].astype(str)  # Convert to string first
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le
        print(f"   ✓ Encoded '{col}'")

# ============================================
# STEP 4: PREPARE FEATURES AND TARGET
# ============================================
print("\n🎯 Step 4: Preparing features and target...")

# Identify the target column (usually 'stroke')
target_col = 'stroke' if 'stroke' in df.columns else 'target'

if target_col not in df.columns:
    print(f"   ✗ ERROR: Could not find target column")
    print(f"   Available columns: {list(df.columns)}")
    exit()

print(f"   ✓ Target column: '{target_col}'")

# Remove id column if it exists (not useful for prediction)
if 'id' in df.columns:
    df = df.drop(columns=['id'])
    print("   ✓ Removed 'id' column (not useful for prediction)")

# Split features (X) and target (y)
X = df.drop(columns=[target_col])
y = df[target_col]

print(f"   ✓ Features shape: {X.shape}")
print(f"   ✓ Stroke cases: {(y == 1).sum()} patients")
print(f"   ✓ No-stroke cases: {(y == 0).sum()} patients")

# Check for class imbalance (this is very common in stroke data)
stroke_pct = (y == 1).sum() / len(y) * 100
print(f"\n   ⚠️  Stroke patients are only {stroke_pct:.2f}% of the data")
print(f"   → We'll use SMOTE-like class weights to handle this")

# ============================================
# STEP 5: SCALE THE FEATURES
# ============================================
print("\n📏 Step 5: Scaling features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("   ✓ Features scaled successfully")

# ============================================
# STEP 6: SPLIT DATA FOR TRAINING
# ============================================
print("\n✂️  Step 6: Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"   ✓ Training set: {len(X_train)} patients")
print(f"   ✓ Testing set: {len(X_test)} patients")

# ============================================
# STEP 7: TRAIN THE MODEL WITH CLASS WEIGHT
# ============================================
print("\n🤖 Step 7: Training Random Forest model (with class weights)...")

# Calculate class weights to handle imbalance
# This tells the model "pay more attention to stroke cases"
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    class_weight='balanced',  # This helps with imbalanced data!
    random_state=42
)
model.fit(X_train, y_train)
print("   ✓ Model training complete!")

# ============================================
# STEP 8: EVALUATE THE MODEL
# ============================================
print("\n📈 Step 8: Evaluating model performance...")
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

print(f"   ✓ Accuracy: {accuracy * 100:.2f}%")
print(f"   ✓ Recall (stroke detection): {recall * 100:.2f}%")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\n   Confusion Matrix:")
print("                 Predicted")
print("                 No Stroke  Stroke")
print(f"   Actual No Stroke    {cm[0,0]}        {cm[0,1]}")
print(f"   Actual Stroke       {cm[1,0]}         {cm[1,1]}")

# Feature importance
print("\n⭐ Step 9: Most important features for stroke prediction:")
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

for i, row in feature_importance.head(5).iterrows():
    print(f"   {i+1}. {row['feature']}: {row['importance'] * 100:.1f}%")

# ============================================
# STEP 9: SAVE THE MODEL
# ============================================
print("\n💾 Step 10: Saving model...")
joblib.dump(model, 'stroke_model.pkl')
joblib.dump(scaler, 'stroke_scaler.pkl')
# Also save the label encoders for later use
joblib.dump(label_encoders, 'stroke_label_encoders.pkl')
print("   ✓ Model saved as 'stroke_model.pkl'")
print("   ✓ Scaler saved as 'stroke_scaler.pkl'")
print("   ✓ Label encoders saved as 'stroke_label_encoders.pkl'")

print("\n" + "=" * 60)
print("✅ STROKE MODEL TRAINING COMPLETE!")
print("=" * 60)