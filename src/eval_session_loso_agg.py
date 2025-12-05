# src/eval_session_loso_agg.py
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.utils import resample
import os

def load_data_session():
    df = pd.read_csv("data/parkinsons.csv")
    y = df["status"].values
    X = df.drop(["name", "status"], axis=1).values
    sessions = df['name'].str.replace(r'(_\d+)$', '', regex=True).values
    return X, y, sessions

def bootstrap_ci_score(scores, n_boot=2000, alpha=0.05, seed=42):
    rng = np.random.RandomState(seed)
    boots = []
    n = len(scores)
    for _ in range(n_boot):
        samp = rng.randint(0, n, n)
        boots.append(np.mean(np.array(scores)[samp]))
    lower = np.percentile(boots, 100 * (alpha/2))
    upper = np.percentile(boots, 100 * (1 - alpha/2))
    return np.mean(scores), (lower, upper)

def run_session_loso(save_csv=True):
    X, y, sessions = load_data_session()
    logo = LeaveOneGroupOut()

    all_y_true = []
    all_y_prob = []
    all_y_pred = []
    per_fold_acc = []
    per_fold_info = []

    for fold, (train_idx, test_idx) in enumerate(logo.split(X, y, groups=sessions), 1):
        Xtr, Xts = X[train_idx], X[test_idx]
        ytr, yts = y[train_idx], y[test_idx]

        model = Pipeline([("scaler", StandardScaler()), ("svc", SVC(probability=True))])
        model.fit(Xtr, ytr)
        probs = model.predict_proba(Xts)[:, 1]
        preds = (probs >= 0.5).astype(int)

        all_y_true.extend(yts.tolist())
        all_y_prob.extend(probs.tolist())
        all_y_pred.extend(preds.tolist())

        acc = accuracy_score(yts, preds)
        per_fold_acc.append(acc)
        per_fold_info.append({
            "fold": fold,
            "n_test": len(yts),
            "n_pos_test": int(np.sum(yts==1)),
            "n_neg_test": int(np.sum(yts==0)),
            "acc": acc
        })
        print(f"Fold {fold:02d}: n_test={len(yts):02d}, pos={int(np.sum(yts==1)):02d}, neg={int(np.sum(yts==0)):02d}, ACC={acc:.4f}")

    # aggregated metrics across all test samples
    y_true_all = np.array(all_y_true)
    y_prob_all = np.array(all_y_prob)
    y_pred_all = np.array(all_y_pred)

    # Aggregated AUC only if both classes present
    if len(np.unique(y_true_all)) > 1:
        agg_auc = roc_auc_score(y_true_all, y_prob_all)
    else:
        agg_auc = float('nan')

    agg_acc = accuracy_score(y_true_all, y_pred_all)

    print("\n===== AGGREGATED METRICS =====")
    print(f"Aggregated ACC: {agg_acc:.4f}")
    print(f"Aggregated AUC: {agg_auc if not np.isnan(agg_auc) else 'nan (single-class)'}")
    print("\nClassification report (aggregated):")
    print(classification_report(y_true_all, y_pred_all, digits=4))
    print("Confusion matrix (aggregated):")
    print(confusion_matrix(y_true_all, y_pred_all))

    # Bootstrap CI for per-fold accuracy mean
    mean_acc, (low_acc, high_acc) = bootstrap_ci_score(per_fold_acc, n_boot=2000)
    print(f"\nPer-fold ACC mean: {mean_acc:.4f}, 95% CI = ({low_acc:.4f}, {high_acc:.4f})")

    if save_csv:
        os.makedirs("results", exist_ok=True)
        pd.DataFrame(per_fold_info).to_csv("results/session_loso_results.csv", index=False)
        pd.DataFrame({
            "y_true": y_true_all.tolist(),
            "y_prob": y_prob_all.tolist(),
            "y_pred": y_pred_all.tolist()
        }).to_csv("results/session_loso_aggregated_predictions.csv", index=False)
        print("\nSaved per-fold info and aggregated predictions to results/")

    return {
        "agg_acc": agg_acc,
        "agg_auc": agg_auc,
        "per_fold_accs": per_fold_acc
    }

if __name__ == "__main__":
    run_session_loso()
