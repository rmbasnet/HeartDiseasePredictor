"""
Training script for Heart Disease Predictor.
Processes the raw data, trains the best model (Random Forest), and saves model + encoders.
"""
import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# ──────────────────────────────────────────────
# 1. Load raw data
# ──────────────────────────────────────────────
df = pd.read_csv("heart.csv")

# The original dataset columns: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, target
# No 'dataset' column in original - notebook merged multiple datasets
# Target is 'target' (0=no disease, 1=disease) - notebook uses 'num' (0-4 severity)

# Rename target to match notebook convention
df = df.rename(columns={'target': 'num'})

# ──────────────────────────────────────────────
# 2. Define feature columns & types
# ──────────────────────────────────────────────
feature_cols = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']

categorical_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
numerical_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']

# ──────────────────────────────────────────────
# 3. Handle missing values (SimpleImputer - most_frequent for categorical)
# ──────────────────────────────────────────────
# Original data appears complete, but we'll be robust
cat_imputer = SimpleImputer(strategy='most_frequent')
num_imputer = SimpleImputer(strategy='median')

for col in categorical_cols:
    if col in df.columns:
        df[col] = cat_imputer.fit_transform(df[[col]])[:, 0]

for col in numerical_cols:
    if col in df.columns:
        df[col] = num_imputer.fit_transform(df[[col]])[:, 0]

# ──────────────────────────────────────────────
# 4. Label encode categorical columns (save encoders for inference)
# ──────────────────────────────────────────────
label_encoders = {}
X = df[feature_cols].copy()

for col in categorical_cols:
    if col in X.columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le

y = df['num']

# ──────────────────────────────────────────────
# 5. Train/test split & train Random Forest (best model from notebook)
# ──────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# ──────────────────────────────────────────────
# 6. Evaluate
# ──────────────────────────────────────────────
y_pred = model.predict(X_test)
print(f"Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ──────────────────────────────────────────────
# 7. Save artifacts
# ──────────────────────────────────────────────
artifacts = {
    'model': model,
    'label_encoders': label_encoders,
    'feature_cols': feature_cols,
    'categorical_cols': categorical_cols,
    'numerical_cols': numerical_cols,
    'cat_imputer': cat_imputer,
    'num_imputer': num_imputer,
    # Target mapping for user-friendly output
    'target_names': {0: 'No Disease', 1: 'Mild', 2: 'Moderate', 3: 'Severe', 4: 'Critical'}
}

joblib.dump(artifacts, 'heart_disease_model.pkl')
print("\n✅ Model saved to heart_disease_model.pkl")

# ──────────────────────────────────────────────
# 8. Print feature info for UI building
# ──────────────────────────────────────────────
print("\n📋 Feature info for UI:")
for col in feature_cols:
    if col in categorical_cols:
        classes = label_encoders[col].classes_.tolist()
        print(f"  {col}: categorical -> {classes}")
    else:
        min_val, max_val = df[col].min(), df[col].max()
        print(f"  {col}: numeric (range: {min_val:.1f} - {max_val:.1f})")