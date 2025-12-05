# src/train_uci_loso_by_session.py
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import re

def load_data_session():
    df = pd.read_csv("data/parkinsons.csv")
    y = df["status"].values
    X = df.drop(["name", "status"], axis=1).values
    names = df['name'].astype(str)
    # remove trailing _<num> to keep session id, e.g. phon_R01_S01_1 -> phon_R01_S01
    sessions = names.str.replace(r'(_\d+)$', '', regex=True).values
    print("Detected sessions:", len(pd.unique(sessions)))
    return X, y, sessions

def loso_by_session():
    X, y, sessions = load_data_session()
    logo = LeaveOneGroupOut()
    fold_acc, fold_auc = [], []

    for fold, (train_idx, test_idx) in enumerate(logo.split(X, y, groups=sessions), 1):
        Xtr, Xts = X[train_idx], X[test_idx]
        ytr, yts = y[train_idx], y[test_idx]

        model = Pipeline([("scaler", StandardScaler()), ("svm", SVC(probability=True))])
        model.fit(Xtr, ytr)
        preds = model.predict(Xts)
        probs = model.predict_proba(Xts)[:, 1]

        acc = accuracy_score(yts, preds)
        try:
            auc = roc_auc_score(yts, probs)
        except ValueError:
            auc = float('nan')

        fold_acc.append(acc)
        fold_auc.append(auc)
        print(f"Fold {fold}: ACC={acc:.4f}, AUC={auc if not np.isnan(auc) else 'nan'}")

    print("\nMean ACC:", np.mean(fold_acc))
    aucs = [a for a in fold_auc if not np.isnan(a)]
    print("Mean AUC:", np.mean(aucs) if len(aucs)>0 else 'nan')

if __name__ == "__main__":
    loso_by_session()
