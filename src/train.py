import os
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score

from src.dataset import load_metadata, build_feature_matrix
from src.models.classical import rf_pipeline, save_model

def train_rf(meta_csv='data/raw/metadata.csv', out_model='models/rf_joblib.pkl'):
    os.makedirs('models', exist_ok=True)

    df = load_metadata(meta_csv)
    X, y = build_feature_matrix(df)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    accs, aucs = [], []

    for train_idx, val_idx in skf.split(X, y):
        Xtr, Xv = X[train_idx], X[val_idx]
        ytr, yv = y[train_idx], y[val_idx]

        model = rf_pipeline()
        model.fit(Xtr, ytr)

        preds = model.predict(Xv)
        probs = model.predict_proba(Xv)[:, 1]

        accs.append(accuracy_score(yv, preds))
        aucs.append(roc_auc_score(yv, probs))

    print("Cross-validation accuracy:", np.mean(accs))
    print("Cross-validation AUC:", np.mean(aucs))

    final = rf_pipeline()
    final.fit(X, y)
    save_model(final, out_model)
    print(f"Model saved to {out_model}")

if __name__ == '__main__':
    train_rf()
