import pandas as pd
import numpy as np
from xgboost import XGBClassifier
import joblib

print("Loading data...")
df = pd.read_csv("Chronickidneydiseases.csv")

features = [
    "SerumCreatinine", 
    "GFR", 
    "ProteinInUrine", 
    "FastingBloodSugar", 
    "HbA1c", 
    "BUNLevels", 
    "SerumElectrolytesSodium"
]
target = "Diagnosis"

print(f"Selecting features: {features}")
X = df[features]
y = df[target]

print("Training XGBoost Model...")
# Using best params from the notebook: {'learning_rate': 0.1, 'max_depth': 5, 'n_estimators': 100, 'subsample': 1.0}
model = XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    subsample=1.0,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

model.fit(X, y)

print("Saving model to xgb_model.pkl...")
joblib.dump(model, "xgb_model.pkl")

# Also save some statistics to build nice distributions in the dashboard if needed
print("Saving feature stats...")
feature_stats = X.describe()
feature_stats.to_csv("feature_stats.csv")

print("Done!")
