from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib

def rf_pipeline(n_estimators=200):
    return Pipeline([
        ('scaler', StandardScaler()),
        ('rf', RandomForestClassifier(
            n_estimators=n_estimators,
            class_weight='balanced',
            random_state=42
        ))
    ])

def save_model(model, path):
    joblib.dump(model, path)

def load_model(path):
    return joblib.load(path)
