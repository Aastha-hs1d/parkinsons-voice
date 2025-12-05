# src/train_uci_loso.py
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import re
import sys
from collections import Counter

def load_data():
    df = pd.read_csv("data/parkinsons.csv")
    y = df["status"].values
    X = df.drop(["name", "status"], axis=1).values

    # Try multiple ways to extract subject id from 'name'
    names = df["name"].astype(str).values
    subjects = []

    # Strategy 1: find R\d+ (common in this dataset)
    for nm in names:
        m = re.search(r'(R\d+)', nm)
        if m:
            subjects.append(m.group(1))
        else:
            subjects.append(None)

    # If many None, fallback to splitting by underscore and taking the middle token or prefix
    if sum(s is None for s in subjects) > 0:
        subjects2 = []
        for nm in names:
            parts = nm.split('_')
            # prefer middle token like phon_R01_S01 -> R01 (parts length 3)
            if len(parts) >= 2:
                # pick the token that looks like R\d+ if present, else the token before last
                token = None
                for p in parts:
                    if re.match(r'R\d+', p):
                        token = p
                        break
                if token is None:
                    token = parts[-2] if len(parts) >= 2 else parts[0]
                subjects2.append(token)
            else:
                subjects2.append(nm)
        # fill in missing
        subjects = [s if s is not None else s2 for s, s2 in zip(subjects, subjects2)]

    # final fallback: use entire name strings
    subjects = [s if s is not None else nm for s, nm in zip(subjects, names)]

    # debug print
    uniq = Counter(subjects)
    print("Detected subjects (count):", len(uniq))
    for k, v in list(uniq.items())[:10]:
        print(f"  {k}: {v} recordings")
    if len(uniq) < 2:
        print("\nERROR: Detected fewer than 2 unique subjects. LOSO requires >=2 subjects.")
        print("Please check 'data/parkinsons.csv' and the 'name' column. Example names:")
        print(names[:10])
        sys.exit(1)

    return X, y, np.array(subjects)


def loso_evaluate():
    X, y, subjects = load_data()
    logo = LeaveOneGroupOut()

    fold_acc = []
    fold_auc = []

    for fold, (train_idx, test_idx) in enumerate(logo.split(X, y, groups=subjects), 1):
        Xtr, Xts = X[train_idx], X[test_idx]
        ytr, yts = y[train_idx], y[test_idx]

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(probability=True))
        ])

        model.fit(Xtr, ytr)
        preds = model.predict(Xts)
        probs = model.predict_proba(Xts)[:, 1]

        acc = accuracy_score(yts, preds)
        # handle case with single-class in test split for roc_auc
        try:
            auc = roc_auc_score(yts, probs)
        except ValueError:
            auc = float('nan')

        fold_acc.append(acc)
        fold_auc.append(auc)

        print(f"Fold {fold}: ACC={acc:.4f}, AUC={auc if not np.isnan(auc) else 'nan'}")

    print("\n===== FINAL LOSO RESULTS =====")
    print(f"Mean Accuracy: {np.mean(fold_acc):.4f}")
    # filter nan aucs
    aucs = [a for a in fold_auc if not np.isnan(a)]
    if len(aucs) > 0:
        print(f"Mean AUC:      {np.mean(aucs):.4f}")
    else:
        print("Mean AUC:      nan (no valid AUCs computed)")

if __name__ == "__main__":
    loso_evaluate()
