"""
DISEASE PREDICTION MODEL TRAINING SCRIPT
This script reads medical data, trains a machine learning model,
and saves it for later use in the web application.
"""

# Import the tools we need
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, recall_score, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')

# ============================================
# STEP 1: LOAD THE DATA
# ============================================
print("=" * 50)
print("STEP 1: Loading the heart disease dataset...")
print("=" * 50)

# Load the CSV file
try:
    df = pd.read_csv('heart_disease.csv/heart_disease.csv')
    print(f"✓ Successfully loaded {len(df)} patient records")
    print(f"✓ Found {len(df.columns)} features/columns")
except FileNotFoundError:
    print("✗ ERROR: Could not find 'heart_disease.csv'")
    print("  Make sure the file is in the same folder as this script")
    exit()

# ============================================
# STEP 2: EXPLORE AND CLEAN THE DATA
# ============================================
print("\n" + "=" * 50)
print("STEP 2: Exploring and cleaning the data...")
print("=" * 50)

# Show first few rows (this is just for information)
print("\nFirst 5 patient records:")
print(df.head())

# Check for missing values
missing = df.isnull().sum().sum()
print(f"\nTotal missing values in dataset: {missing}")

if missing > 0:
    print("✓ Handling missing values by filling with median...")
    df = df.fillna(df.select_dtypes(include=['number']).median())

# ============================================
# STEP 3: PREPARE FEATURES AND TARGET
# ============================================
print("\n" + "=" * 50)
print("STEP 3: Preparing features and target...")
print("=" * 50)

# Identify the target column (looks for common names)
target_column = None
for col in ['target', 'num', 'disease', 'HeartDisease']:
    if col in df.columns:
        target_column = col
        break

if target_column is None:
    print("✗ ERROR: Could not find a target column")
    print("  Look for columns named 'target', 'num', or 'disease'")
    print(f"  Available columns: {list(df.columns)}")
    exit()

print(f"✓ Using '{target_column}' as the target (what we want to predict)")

# Split features (X) and target (y)
X = df.drop(columns=[target_column, 'source'])  # All columns except target and source
y = df[target_column]  # Just the target column

print(f"✓ Features shape: {X.shape} (rows x columns)")
print(f"✓ Target shape: {y.shape}")
print(f"✓ Disease cases: {(y == 1).sum()} patients")
print(f"✓ Healthy cases: {(y == 0).sum()} patients")

# ============================================
# STEP 4: NORMALIZE THE FEATURES
# ============================================
print("\n" + "=" * 50)
print("STEP 4: Normalizing features...")
print("=" * 50)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("✓ Features scaled to same range (important for accurate predictions)")

# ============================================
# STEP 5: SPLIT INTO TRAINING AND TESTING
# ============================================
print("\n" + "=" * 50)
print("STEP 5: Splitting data for training and testing...")
print("=" * 50)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"✓ Training set: {len(X_train)} patients")
print(f"✓ Testing set: {len(X_test)} patients")

# ============================================
# STEP 6: TRAIN THE MODEL
# ============================================
print("\n" + "=" * 50)
print("STEP 6: Training the Random Forest model...")
print("=" * 50)

model = RandomForestClassifier(
    n_estimators=100,  # Number of decision trees
    max_depth=10,       # How deep each tree can grow
    random_state=42     # Ensures reproducible results
)

model.fit(X_train, y_train)
print("✓ Model training complete!")

# ============================================
# STEP 7: EVALUATE THE MODEL
# ============================================
print("\n" + "=" * 50)
print("STEP 7: Evaluating model performance...")
print("=" * 50)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
recall = recall_score(y_test, y_pred, average='weighted')

print(f"✓ Accuracy: {accuracy * 100:.2f}%")
print(f"✓ Recall (how well we catch disease cases): {recall * 100:.2f}%")

# Show confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print("                 Predicted")
print("                 Healthy  Disease")
print(f"Actual Healthy     {cm[0,0]}       {cm[0,1]}")
print(f"Actual Disease     {cm[1,0]}        {cm[1,1]}")

# Feature importance (what factors matter most)
print("\n" + "=" * 50)
print("STEP 8: Which features are most important?")
print("=" * 50)

feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 5 most important factors for prediction:")
for i, row in feature_importance.head(5).iterrows():
    print(f"  {i+1}. {row['feature']}: {row['importance'] * 100:.1f}%")

# ============================================
# STEP 8: SAVE THE MODEL AND SCALER
# ============================================
print("\n" + "=" * 50)
print("STEP 9: Saving model for web application...")
print("=" * 50)

joblib.dump(model, 'disease_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("✓ Model saved as 'disease_model.pkl'")
print("✓ Scaler saved as 'scaler.pkl'")

print("\n" + "=" * 50)
print("✅ MODEL TRAINING COMPLETE!")
print("=" * 50)
print("\nYou can now run the web application using app.py")