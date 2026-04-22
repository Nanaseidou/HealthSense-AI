"""
DIABETES PREDICTION MODEL TRAINING SCRIPT
This script trains a model to predict diabetes risk using patient data
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, recall_score, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("🩸 DIABETES PREDICTION MODEL TRAINING")
print("=" * 60)

# ============================================
# STEP 1: LOAD THE DIABETES DATASET
# ============================================
print("\n📂 Step 1: Loading diabetes dataset...")

try:
    df = pd.read_csv('diabetes_data.csv')
    print(f"   ✓ Loaded {len(df)} patient records")
    print(f"   ✓ Found {len(df.columns)} features")
except FileNotFoundError:
    print("   ✗ ERROR: Could not find 'diabetes_data.csv'")
    print("   Make sure the file is in the same folder as this script")
    exit()

# ============================================
# STEP 2: EXPLORE THE DATA
# ============================================
print("\n📊 Step 2: Exploring the data...")
print("\n   First few rows:")
print(df.head())

# Check for missing values (some datasets have zeros that should be null)
print(f"\n   Missing values: {df.isnull().sum().sum()}")

# For diabetes dataset, some columns use 0 as missing value (like Glucose, BP)
# Let's handle this carefully
print("\n   Checking for invalid zero values...")
zero_columns = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in zero_columns:
    if col in df.columns:
        zero_count = (df[col] == 0).sum()
        if zero_count > 0:
            print(f"   ⚠️  {col}: {zero_count} records have value 0 (likely missing)")
            # Replace 0 with median for these columns
            median_val = df[df[col] != 0][col].median()
            df[col] = df[col].replace(0, median_val)
            print(f"      → Replaced with median: {median_val:.1f}")

# ============================================
# STEP 3: PREPARE FEATURES AND TARGET
# ============================================
print("\n🎯 Step 3: Preparing features and target...")

# Identify the target column (usually 'Outcome' for diabetes)
target_col = 'Outcome' if 'Outcome' in df.columns else 'diabetes'

if target_col not in df.columns:
    print(f"   ✗ ERROR: Could not find target column")
    print(f"   Available columns: {list(df.columns)}")
    exit()

print(f"   ✓ Target column: '{target_col}'")

# Split features (X) and target (y)
X = df.drop(columns=[target_col])
y = df[target_col]

print(f"   ✓ Features shape: {X.shape}")
print(f"   ✓ Diabetes cases: {(y == 1).sum()} patients")
print(f"   ✓ Healthy cases: {(y == 0).sum()} patients")

# ============================================
# STEP 4: SCALE THE FEATURES
# ============================================
print("\n📏 Step 4: Scaling features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("   ✓ Features scaled successfully")

# ============================================
# STEP 5: SPLIT DATA FOR TRAINING
# ============================================
print("\n✂️  Step 5: Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"   ✓ Training set: {len(X_train)} patients")
print(f"   ✓ Testing set: {len(X_test)} patients")

# ============================================
# STEP 6: TRAIN THE MODEL
# ============================================
print("\n🤖 Step 6: Training Random Forest model...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42
)
model.fit(X_train, y_train)
print("   ✓ Model training complete!")

# ============================================
# STEP 7: EVALUATE THE MODEL
# ============================================
print("\n📈 Step 7: Evaluating model performance...")
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

print(f"   ✓ Accuracy: {accuracy * 100:.2f}%")
print(f"   ✓ Recall (disease detection): {recall * 100:.2f}%")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\n   Confusion Matrix:")
print("                 Predicted")
print("                 Healthy  Diabetes")
print(f"   Actual Healthy     {cm[0,0]}       {cm[0,1]}")
print(f"   Actual Diabetes    {cm[1,0]}        {cm[1,1]}")

# Feature importance
print("\n⭐ Step 8: Most important features for diabetes prediction:")
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

for i, row in feature_importance.head(5).iterrows():
    print(f"   {i+1}. {row['feature']}: {row['importance'] * 100:.1f}%")

# ============================================
# STEP 8: SAVE THE MODEL
# ============================================
print("\n💾 Step 9: Saving model...")
joblib.dump(model, 'diabetes_model.pkl')
joblib.dump(scaler, 'diabetes_scaler.pkl')
print("   ✓ Model saved as 'diabetes_model.pkl'")
print("   ✓ Scaler saved as 'diabetes_scaler.pkl'")

print("\n" + "=" * 60)
print("✅ DIABETES MODEL TRAINING COMPLETE!")
print("=" * 60)