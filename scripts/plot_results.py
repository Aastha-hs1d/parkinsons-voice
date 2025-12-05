# scripts/plot_results.py
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay

os.makedirs("figures", exist_ok=True)

# Load hybrid aggregated results (created earlier)
hyb_path = "results/aggregated_hybrid_predictions.csv"
base_path = "results/session_loso_aggregated_predictions.csv"  # may or may not exist

if not os.path.exists(hyb_path):
    raise SystemExit("Cannot find results/aggregated_hybrid_predictions.csv — run the evaluation scripts first.")

hyb = pd.read_csv(hyb_path)

# baseline probs: prefer the baseline CSV if present, otherwise use column from hybrid CSV
if os.path.exists(base_path):
    base = pd.read_csv(base_path)
    y_true = base['y_true'].values
    probs_base = base['y_prob'].values
else:
    # fallback
    y_true = hyb['true'].values
    probs_base = hyb['prob_baseline'].values

probs_hyb = hyb['prob_hybrid'].values
y_true = np.array(y_true)

# ROC curves
fpr_b, tpr_b, _ = roc_curve(y_true, probs_base)
fpr_h, tpr_h, _ = roc_curve(y_true, probs_hyb)
auc_b = auc(fpr_b, tpr_b)
auc_h = auc(fpr_h, tpr_h)

plt.figure(figsize=(6,6))
plt.plot(fpr_b, tpr_b, label=f"Baseline (AUC={auc_b:.3f})", linewidth=2)
plt.plot(fpr_h, tpr_h, label=f"Hybrid (AUC={auc_h:.3f})", linewidth=2)
plt.plot([0,1],[0,1],'k--', linewidth=0.8)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC: Baseline vs Hybrid (aggregated)")
plt.legend(loc="lower right")
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig("figures/roc_baseline_vs_hybrid.png", dpi=200)
plt.close()
print("Saved figures/roc_baseline_vs_hybrid.png")

# Confusion matrix (hybrid)
y_pred_h = hyb['pred_hybrid'].values
cm = confusion_matrix(y_true, y_pred_h)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0,1])
fig, ax = plt.subplots(figsize=(4,4))
disp.plot(ax=ax, cmap='Blues', values_format='d')
ax.set_title("Hybrid - Confusion Matrix (aggregated)")
plt.tight_layout()
plt.savefig("figures/confusion_hybrid.png", dpi=200)
plt.close()
print("Saved figures/confusion_hybrid.png")

# Per-fold hybrid ACC boxplot
pf = pd.read_csv("results/per_fold_hybrid.csv")
accs = pf['acc_hybrid'].values
plt.figure(figsize=(4,4))
plt.boxplot(accs, vert=True, labels=["Hybrid"])
plt.ylabel("Accuracy")
plt.title("Per-fold Hybrid Accuracy")
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig("figures/hybrid_acc_boxplot.png", dpi=200)
plt.close()
print("Saved figures/hybrid_acc_boxplot.png")
