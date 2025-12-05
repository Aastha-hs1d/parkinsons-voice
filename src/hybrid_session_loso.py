# src/hybrid_session_loso.py
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import os
from src.fuzzy_logic import fuzzy_score

def load_data_session():
    df = pd.read_csv("data/parkinsons.csv")
    y = df["status"].values
    X = df.drop(["name", "status"], axis=1).values
    sessions = df['name'].str.replace(r'(_\d+)$', '', regex=True).values
    return X, y, sessions, df

def bootstrap_ci(values, n_boot=2000, alpha=0.05, seed=42):
    rng = np.random.RandomState(seed)
    n = len(values)
    boots = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        boots.append(np.mean(np.array(values)[idx]))
    lower = np.percentile(boots, 100 * (alpha / 2))
    upper = np.percentile(boots, 100 * (1 - alpha / 2))
    return np.mean(values), (lower, upper)

def run_hybrid(alpha=0.7, save_csv=True):
    """
    alpha: weight for ML probability in final fusion.
           final = alpha * ml_prob + (1-alpha) * fuzzy_score
    """
    X, y, sessions, df = load_data_session()
    logo = LeaveOneGroupOut()

    # containers
    all_true = []
    all_prob_baseline = []
    all_pred_baseline = []
    all_prob_hybrid = []
    all_pred_hybrid = []

    per_fold = []

    for fold, (train_idx, test_idx) in enumerate(logo.split(X, y, groups=sessions), 1):
        Xtr, Xts = X[train_idx], X[test_idx]
        ytr, yts = y[train_idx], y[test_idx]
        df_ts = df.iloc[test_idx]

        model = Pipeline([("scaler", StandardScaler()), ("svc", SVC(probability=True))])
        model.fit(Xtr, ytr)

        prob_baseline = model.predict_proba(Xts)[:, 1]
        pred_baseline = (prob_baseline >= 0.5).astype(int)

        # compute fuzzy scores from jitter/shimmer/hnr columns - try common names
        jitter_col = None
        shimmer_col = None
        hnr_col = None
        for c in df.columns:
            cl = c.lower()
            if 'jitter' in cl and jitter_col is None:
                jitter_col = c
            if 'shimmer' in cl and shimmer_col is None:
                shimmer_col = c
            if 'hnr' in cl or 'nhr' in cl:
                # prefer HNR if exists, else NHR (note NHR is inverse; we will pass NHR directly)
                if 'hnr' in cl:
                    hnr_col = c
                elif hnr_col is None:
                    hnr_col = c

        # if none found, use placeholders
        if jitter_col is None: jitter_col = None
        if shimmer_col is None: shimmer_col = None
        if hnr_col is None: hnr_col = None

        fuzzy_scores = []
        for idx, row in df_ts.iterrows():
            try:
                j = float(row[jitter_col]) if jitter_col and not pd.isna(row[jitter_col]) else 0.006
            except Exception:
                j = 0.006
            try:
                s = float(row[shimmer_col]) if shimmer_col and not pd.isna(row[shimmer_col]) else 0.05
            except Exception:
                s = 0.05
            try:
                h = float(row[hnr_col]) if hnr_col and not pd.isna(row[hnr_col]) else 20.0
            except Exception:
                h = 20.0
            # If column is NHR (noise-to-harmonics), keep as-is; fuzzy system expects HNR-ish ranges
            fuzzy_scores.append(fuzzy_score(j, s, h))

        fuzzy_scores = np.array(fuzzy_scores)
        prob_hybrid = alpha * prob_baseline + (1 - alpha) * fuzzy_scores
        pred_hybrid = (prob_hybrid >= 0.5).astype(int)

        # accumulate
        all_true.extend(yts.tolist())
        all_prob_baseline.extend(prob_baseline.tolist())
        all_pred_baseline.extend(pred_baseline.tolist())
        all_prob_hybrid.extend(prob_hybrid.tolist())
        all_pred_hybrid.extend(pred_hybrid.tolist())

        acc_b = accuracy_score(yts, pred_baseline)
        acc_h = accuracy_score(yts, pred_hybrid)
        try:
            auc_b = roc_auc_score(yts, prob_baseline) if len(np.unique(yts)) > 1 else float('nan')
        except Exception:
            auc_b = float('nan')
        try:
            auc_h = roc_auc_score(yts, prob_hybrid) if len(np.unique(yts)) > 1 else float('nan')
        except Exception:
            auc_h = float('nan')

        per_fold.append({
            "fold": fold,
            "n_test": len(yts),
            "acc_baseline": acc_b,
            "auc_baseline": auc_b,
            "acc_hybrid": acc_h,
            "auc_hybrid": auc_h
        })

        print(f"Fold {fold:02d}: baseline ACC={acc_b:.4f}, hybrid ACC={acc_h:.4f}, baseline AUC={auc_b if not np.isnan(auc_b) else 'nan'}, hybrid AUC={auc_h if not np.isnan(auc_h) else 'nan'}")

    # aggregated metrics
    y_true_all = np.array(all_true)
    prob_b_all = np.array(all_prob_baseline)
    pred_b_all = np.array(all_pred_baseline)
    prob_h_all = np.array(all_prob_hybrid)
    pred_h_all = np.array(all_pred_hybrid)

    agg_acc_b = accuracy_score(y_true_all, pred_b_all)
    agg_acc_h = accuracy_score(y_true_all, pred_h_all)

    agg_auc_b = roc_auc_score(y_true_all, prob_b_all) if len(np.unique(y_true_all)) > 1 else float('nan')
    agg_auc_h = roc_auc_score(y_true_all, prob_h_all) if len(np.unique(y_true_all)) > 1 else float('nan')

    print("\n===== AGGREGATED METRICS =====")
    print(f"Baseline - ACC: {agg_acc_b:.4f} | AUC: {agg_auc_b if not np.isnan(agg_auc_b) else 'nan'}")
    print(f"Hybrid    - ACC: {agg_acc_h:.4f} | AUC: {agg_auc_h if not np.isnan(agg_auc_h) else 'nan'}")

    print("\nClassification report (Hybrid):")
    print(classification_report(y_true_all, pred_h_all, digits=4))
    print("Confusion matrix (Hybrid):")
    print(confusion_matrix(y_true_all, pred_h_all))

    # per-fold acc bootstrap CI for hybrid ACCs
    accs = [p['acc_hybrid'] for p in per_fold]
    mean_acc, (low, high) = bootstrap_ci(accs, n_boot=2000)
    print(f"\nHybrid per-fold ACC mean: {mean_acc:.4f}, 95% CI = ({low:.4f}, {high:.4f})")

    if save_csv:
        os.makedirs("results", exist_ok=True)
        pd.DataFrame(per_fold).to_csv("results/per_fold_hybrid.csv", index=False)
        pd.DataFrame({
            "true": y_true_all.tolist(),
            "prob_baseline": prob_b_all.tolist(),
            "pred_baseline": pred_b_all.tolist(),
            "prob_hybrid": prob_h_all.tolist(),
            "pred_hybrid": pred_h_all.tolist()
        }).to_csv("results/aggregated_hybrid_predictions.csv", index=False)
        print("\nSaved results to results/")

    return {
        "agg_baseline_acc": agg_acc_b,
        "agg_baseline_auc": agg_auc_b,
        "agg_hybrid_acc": agg_acc_h,
        "agg_hybrid_auc": agg_auc_h,
        "per_fold": per_fold
    }

if __name__ == "__main__":
    run_hybrid(alpha=0.7, save_csv=True)
