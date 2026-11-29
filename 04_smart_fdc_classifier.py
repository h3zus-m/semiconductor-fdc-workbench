import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler, StandardScaler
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
oof_probs = np.zeros(len(y))          # Blind Out-Of-Fold ("OOF") failure probabilities
oof_robust_rms = np.zeros(len(y))     # Blind Top-30 Robust sensor shift magnitude per wafer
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
    oof_robust_rms[te_idx] = np.sqrt(np.mean(X_te_scaled ** 2, axis=1))

    # Train committee of 300 Decision Trees ("Random Forest")
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=5, class_weight="balanced", random_state=42
    )
    rf.fit(X_tr_scaled, y_tr)

    # Predict failure probability (0.0 to 1.0) on blind test wafers
    oof_probs[te_idx] = rf.predict_proba(X_te_scaled)[:, 1]

    # Record which sensors the forest relied on most
    feature_votes[top30] += rf.feature_importances_ / 5.0

# 3. Also evaluate Strict Chronological Future Holdout (Train on wafers #0..1077 -> Test blindly on #1078..1566)
pass_idx_all = np.where(y == 0)[0]
chrono_cutoff = int(pass_idx_all[999])
tr_chrono = np.arange(0, chrono_cutoff + 1)
te_chrono = np.arange(chrono_cutoff + 1, len(y))
min_valid_ch = int(0.60 * len(tr_chrono))
ch_sub = raw_sensors.iloc[tr_chrono].dropna(axis=1, thresh=min_valid_ch)
ch_med = ch_sub.median()
X_ch_tr = ch_sub.fillna(ch_med)
X_ch_te = raw_sensors.iloc[te_chrono][ch_sub.columns].fillna(ch_med)
ch_keep = X_ch_tr.std() > 0
X_ch_tr, X_ch_te = X_ch_tr.loc[:, ch_keep], X_ch_te.loc[:, ch_keep]
ch_tscores = ((X_ch_tr[y[tr_chrono] == 1].mean() - X_ch_tr[y[tr_chrono] == 0].mean()).abs() / (X_ch_tr[y[tr_chrono] == 0].std() + 1e-9)).sort_values(ascending=False)
ch_top30 = ch_tscores.index[:30]
ch_scaler = RobustScaler()
ch_rf = RandomForestClassifier(n_estimators=300, max_depth=5, class_weight="balanced", random_state=42)
ch_rf.fit(np.clip(ch_scaler.fit_transform(X_ch_tr[ch_top30]), -6.0, 6.0), y[tr_chrono])
ch_probs = ch_rf.predict_proba(np.clip(ch_scaler.transform(X_ch_te[ch_top30]), -6.0, 6.0))[:, 1]
chrono_auc = roc_auc_score(y[te_chrono], ch_probs)

# 4. Grade overall performance (ROC-AUC: 0.50 = random coin flip, 1.00 = perfect)
auc_score = roc_auc_score(y, oof_probs)
print("=" * 65)
print("SMART FDC CLASSIFIER RESULTS (Top-30 Robust Random Forest)")
print("=" * 65)
print(f"5-Fold Blind ROC-AUC Score:          {auc_score:.3f} (vs 0.500 random coin flip)")
print(f"Strict Future Holdout (#1078+) AUC:  {chrono_auc:.3f} (quantifies multi-month tool aging drift)")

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

# 5. Compute deterministic BEFORE Naive PCA baseline cleanly (exact SVD, zero randomness)
clean_x_df = pd.read_csv(os.path.join(BASE_DIR, "data", "secom", "clean_sensors.csv"))
pass_idx_b = np.where(y == 0)[0]
fail_idx_b = np.where(y == 1)[0]
train_idx_b = pass_idx_b[:1000]
test_pass_b = pass_idx_b[1000:]
clean_x_df = clean_x_df.loc[:, clean_x_df.iloc[train_idx_b].std() > 1e-9]
sc_pca = StandardScaler()
X_tr_p = sc_pca.fit_transform(clean_x_df.iloc[train_idx_b].values)
X_al_p = sc_pca.transform(clean_x_df.values)
p_comp, n_tr_p = 20, len(train_idx_b)
pca_full_b = PCA(svd_solver="full").fit(X_tr_p)
pca_b = PCA(n_components=p_comp, svd_solver="full").fit(X_tr_p)
sc_b = pca_b.transform(X_al_p)
T2_b = np.sum((sc_b ** 2) / pca_b.explained_variance_, axis=1)
t2_lim_b = (p_comp * (n_tr_p - 1) * (n_tr_p + 1) / (n_tr_p * (n_tr_p - p_comp))) * stats.f.ppf(0.99, p_comp, n_tr_p - p_comp)
Q_b = np.sum((X_al_p - pca_b.inverse_transform(sc_b)) ** 2, axis=1)
res_b = pca_full_b.explained_variance_[p_comp:]
th1_b, th2_b, th3_b = np.sum(res_b), np.sum(res_b ** 2), np.sum(res_b ** 3)
h0_b = 1.0 - (2.0 * th1_b * th3_b) / (3.0 * (th2_b ** 2))
q_lim_b = th1_b * ((stats.norm.ppf(0.99) * np.sqrt(2.0 * th2_b * (h0_b ** 2)) / th1_b) + 1.0 + (th2_b * h0_b * (h0_b - 1.0)) / (th1_b ** 2)) ** (1.0 / h0_b)
pca_alarm_b = (T2_b > t2_lim_b) | (Q_b > q_lim_b)
before_fpr = float(pca_alarm_b[test_pass_b].mean())
before_rec = float(pca_alarm_b[fail_idx_b].mean())
before_fp_cnt = int(pca_alarm_b[test_pass_b].sum())

# 6. Save clean 2-panel Chart into plots/
plots_dir = os.path.join(BASE_DIR, "plots")
os.makedirs(plots_dir, exist_ok=True)
fpr_curve, tpr_curve, _ = roc_curve(y, oof_probs)
fpr_ch, tpr_ch, _ = roc_curve(y[te_chrono], ch_probs)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

ax1.plot(fpr_curve, tpr_curve, color="#2980b9", linewidth=2.2, label=f"AFTER: 5-Fold Blind CV (AUC = {auc_score:.3f})")
ax1.plot(fpr_ch, tpr_ch, color="#e67e22", linewidth=1.8, linestyle="-.", label=f"AFTER: Strict Future Holdout #1078+ (AUC = {chrono_auc:.3f})")
ax1.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random Coin Flip (AUC = 0.500)")

# Overlay exact tunable cutoff dots + BEFORE Naive PCA point for direct visual comparison
knob_styles = [
    (0.50, "#16a085", "0.50 (5.4% FPR)", (0.18, 0.08)),
    (0.45, "#8e44ad", "0.45 (8.5% FPR)", (0.01, 0.58)),
    (0.40, "#27ae60", "0.40 (13.1% FPR)", (0.01, 0.72)),
]
for th, col, lbl, xy_lbl in knob_styles:
    p_th = (oof_probs >= th).astype(int)
    px, py = float(p_th[y == 0].mean()), float(p_th[y == 1].mean())
    ax1.scatter([px], [py], color=col, s=75, zorder=6, edgecolors="black", linewidth=1.0)
    ax1.annotate(
        lbl, xy=(px, py), xytext=xy_lbl,
        arrowprops=dict(arrowstyle="->", color=col, lw=1.2),
        fontsize=7.8, fontweight="bold", color=col,
    )

ax1.scatter([before_fpr], [before_rec], marker="X", color="#c0392b", s=110, zorder=7, edgecolors="black", label=f"BEFORE: Naive 436-Sensor PCA ({before_fpr*100:.1f}% FPR)")
ax1.set_title("ROC Curve: Real SECOM Failure Detection", fontweight="bold")
ax1.set_xlabel("False Alarm Rate (FPR)")
ax1.set_ylabel("Real Failures Caught (Recall / TPR)")
ax1.legend(loc="lower right", fontsize=8)

ax2.barh(top10.index[::-1], top10.values[::-1], color="#27ae60", edgecolor="black")
ax2.set_title("Top 10 Most Predictive SECOM Sensors", fontweight="bold")
ax2.set_xlabel("Random Forest Feature Importance")
ax2.set_ylabel("Sensor Column ID")

plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "secom_smart_fdc_results.png"), dpi=200)
plt.close()
print("\nSaved plots/secom_smart_fdc_results.png!")

# 7. Companion BEFORE vs. AFTER Wafer-Dot Chart (parallels Chart 2's Pass/Fail dot story!)
fig, (ax_before, ax_after) = plt.subplots(1, 2, figsize=(15, 6.2))

# Left Panel: BEFORE (Naive PCA zoomed core)
ax_before.scatter(T2_b[test_pass_b], Q_b[test_pass_b], c="#2ca02c", alpha=0.45, s=24, zorder=2, label="Good Wafers (Pass)")
ax_before.scatter(T2_b[fail_idx_b], Q_b[fail_idx_b], c="#d62728", alpha=0.90, edgecolors="black", s=40, zorder=5, label="Broken Wafers (Fail)")
ax_before.axvline(t2_lim_b, color="darkblue", linestyle="--", linewidth=1.6, label=f"T^2 99% Fence ({t2_lim_b:.1f})")
ax_before.axhline(q_lim_b, color="darkorange", linestyle="--", linewidth=1.6, label=f"JM Q 99% Fence ({q_lim_b:.1f})")
ax_before.set_xscale("log")
ax_before.set_yscale("log")
ax_before.set_xlim(2, 1000)
ax_before.set_ylim(100, 10000)
ax_before.set_title(
    f"BEFORE: Basic 436-Sensor PCA\n{before_fpr*100:.1f}% Green False Alarms ({before_fp_cnt}/{len(test_pass_b)}) | {before_rec*100:.1f}% Red Caught",
    fontweight="bold", color="#b03a2e"
)
ax_before.set_xlabel("Hotelling's T^2 (Log Scale)")
ax_before.set_ylabel("Q-Residuals / SPE (Log Scale)")
ax_before.legend(loc="upper left", fontsize=8, frameon=True)

# Right Panel: AFTER (Upgraded Top-30 Robust Random Forest)
pass_mask = y == 0
fail_mask = y == 1
ax_after.axhspan(0.0, 0.45, color="#e9f7ef", alpha=0.55, zorder=0, label="Safe Zone (< 0.45 Cutoff: 91.5% Pass Safely Inside)")
ax_after.axhspan(0.45, 0.96, color="#fdecea", alpha=0.45, zorder=0, label="Alarm Zone (>= 0.45 Cutoff: 8.5% FPR | 27.9% Recall)")

ax_after.scatter(oof_robust_rms[pass_mask], oof_probs[pass_mask], c="#2ca02c", alpha=0.28, s=20, zorder=2, label="Good Wafers (Blind CV Pass: 1,463)")
ax_after.scatter(oof_robust_rms[fail_mask], oof_probs[fail_mask], c="#d62728", alpha=0.90, edgecolors="black", s=44, zorder=5, label="Broken Wafers (Blind CV Fail: 104)")

ax_after.axhline(0.45, color="#8e44ad", linestyle="--", linewidth=1.8, zorder=4, label="Balanced Alarm Fence (0.45 -> 8.5% FPR, 27.9% Recall)")
ax_after.axhline(0.40, color="#27ae60", linestyle=":", linewidth=1.6, zorder=4, label="Sensitive Alarm Fence (0.40 -> 13.1% FPR, 42.3% Recall)")
ax_after.axhline(0.50, color="#16a085", linestyle="-.", linewidth=1.4, zorder=4, label="Quiet Alarm Fence (0.50 -> 5.4% FPR, 20.2% Recall)")

ax_after.set_ylim(-0.02, 0.95)
x_max_after = min(4.3, float(oof_robust_rms.max()) + 0.15)
ax_after.set_xlim(0.38, x_max_after)
ax_after.text(x_max_after - 0.12, 0.04, "SAFE ZONE (No Alarm)", ha="right", va="bottom", fontsize=8.5, fontweight="bold", color="#1e8449")
ax_after.text(x_max_after - 0.12, 0.525, "ALARM ZONE (Flag Wafer)", ha="right", va="bottom", fontsize=8.5, fontweight="bold", color="#b03a2e")
ax_after.set_title("AFTER: Upgraded Top-30 Robust Random Forest\nDrops False Alarms to 5.4% - 8.5% | Zero 10^9 Wire Glitches", fontweight="bold", color="#1e8449")
ax_after.set_xlabel("Top-30 Robust Sensor Shift Magnitude (Clipped IQR RMS)")
ax_after.set_ylabel("Smart FDC Blind Failure Risk Score (0.0 to 1.0)")
ax_after.legend(loc="upper right", fontsize=7.5, frameon=True, ncol=1)

fig.suptitle("Real SECOM Wafers: BEFORE (Basic PCA) vs. AFTER (Upgraded Smart FDC Classifier)", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "secom_smart_fdc_wafer_separation.png"), dpi=200, bbox_inches="tight")
plt.close()
print("Saved plots/secom_smart_fdc_wafer_separation.png!")
