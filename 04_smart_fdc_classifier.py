import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 1. Load raw SECOM factory data so all cleaning & scaling stays 100% leak-free inside each CV fold
raw_sensors = pd.read_csv(os.path.join(BASE_DIR, "data", "secom", "secom.data"), header=None, sep=r"\s+", na_values="NaN")
raw_sensors.columns = [str(c) for c in raw_sensors.columns]
labels = pd.read_csv(os.path.join(BASE_DIR, "data", "secom", "clean_labels.csv"))
y = (labels["Quality"].values == 1).astype(int)  # 0 = Pass, 1 = Fail

# 2. Fair 5-Fold Stratified Cross-Validation (5 test rounds, balanced Pass/Fail in each)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_probs = np.zeros(len(y))  # Stores blind Out-Of-Fold ("OOF") failure probabilities
feature_votes = pd.Series(0.0, index=raw_sensors.columns)

for _, (tr_idx, te_idx) in enumerate(skf.split(raw_sensors, y), 1):
    y_tr = y[tr_idx]

    # Strict fold-local cleaning: filter >40% NaN, fill median, drop zero-variance INSIDE train fold only
    min_valid_tr = int(0.60 * len(tr_idx))
    tr_sub = raw_sensors.iloc[tr_idx].dropna(axis=1, thresh=min_valid_tr)
    fold_medians = tr_sub.median()
    X_tr = tr_sub.fillna(fold_medians)
    X_te = raw_sensors.iloc[te_idx][tr_sub.columns].fillna(fold_medians)

    non_constant = X_tr.std() > 0
    X_tr = X_tr.loc[:, non_constant]
    X_te = X_te.loc[:, non_constant]

    # Select Top 30 discriminant sensors INSIDE this training fold only (zero test-set leakage!)
    tr_pass = X_tr[y_tr == 0]
    tr_fail = X_tr[y_tr == 1]
    t_scores = ((tr_fail.mean() - tr_pass.mean()).abs() / (tr_pass.std() + 1e-9)).sort_values(ascending=False)
    top30 = t_scores.index[:30]

    # Outlier-proof scaling (RobustScaler + cap extreme glitches at +/- 6 IQR)
    scaler = RobustScaler()
    X_tr_scaled = np.clip(scaler.fit_transform(X_tr[top30]), -6.0, 6.0)
    X_te_scaled = np.clip(scaler.transform(X_te[top30]), -6.0, 6.0)

    # Train committee of 300 Decision Trees ("Random Forest")
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=5, class_weight="balanced", random_state=42
    )
    rf.fit(X_tr_scaled, y_tr)

    # Predict failure probability (0.0 to 1.0) on blind test wafers
    oof_probs[te_idx] = rf.predict_proba(X_te_scaled)[:, 1]

    # Record which sensors the forest relied on most
    feature_votes[top30] += rf.feature_importances_ / 5.0

# 3. Grade overall performance (ROC-AUC: 0.50 = random coin flip, 1.00 = perfect)
auc_score = roc_auc_score(y, oof_probs)
print("=" * 65)
print("SMART FDC CLASSIFIER RESULTS (Top-30 Robust Random Forest)")
print("=" * 65)
print(f"5-Fold Blind ROC-AUC Score: {auc_score:.3f} (vs 0.500 random coin flip)")

# Compare alarm thresholds (False Positive Rate vs Recall)
for th in [0.40, 0.45, 0.50]:
    preds = (oof_probs >= th).astype(int)
    fpr = preds[y == 0].mean() * 100
    rec = preds[y == 1].mean() * 100
    print(f"  Alarm Cutoff >= {th:.2f} -> False Alarms (FPR): {fpr:5.1f}% | Failures Caught (Recall): {rec:5.1f}%")

# Print Top 10 Culprit Sensors across the entire factory
top10 = feature_votes.sort_values(ascending=False).head(10)
print("\nTop 10 Most Important Factory Sensors:")
for col_name, imp in top10.items():
    print(f"  Sensor Column '{col_name}': Importance = {imp:.4f}")

# 4. Save clean 2-panel Chart into plots/
plots_dir = os.path.join(BASE_DIR, "plots")
os.makedirs(plots_dir, exist_ok=True)
fpr_curve, tpr_curve, _ = roc_curve(y, oof_probs)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

ax1.plot(fpr_curve, tpr_curve, color="#2980b9", linewidth=2.2, label=f"Smart FDC Random Forest (AUC = {auc_score:.3f})")
ax1.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random Coin Flip (AUC = 0.500)")
ax1.set_title("ROC Curve: Real SECOM Failure Detection", fontweight="bold")
ax1.set_xlabel("False Alarm Rate (FPR)")
ax1.set_ylabel("Real Failures Caught (Recall / TPR)")
ax1.legend(loc="lower right")

ax2.barh(top10.index[::-1], top10.values[::-1], color="#27ae60", edgecolor="black")
ax2.set_title("Top 10 Most Predictive SECOM Sensors", fontweight="bold")
ax2.set_xlabel("Random Forest Feature Importance")
ax2.set_ylabel("Sensor Column ID")

plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "secom_smart_fdc_results.png"), dpi=200)
plt.close()
print("\nSaved plots/secom_smart_fdc_results.png!")
