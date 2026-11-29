"""
spc_anomaly_engine.py
======================
Implements PhD-grade Statistical Process Control (SPC) and Multivariate Fault
Detection & Classification (FDC) algorithms over semiconductor chamber telemetry.

Upgrades & Verification:
1. Parameterized SQLite queries with proper timestamp ordering.
2. All 8 Nelson Run Rules (Western Electric extended) + Subgroup X-bar & R (Range) Charts.
3. Exponentially Weighted Moving Average (EWMA) + Tabular CUSUM (Cumulative Sum) using clean baseline stats.
4. Multivariate PCA with EXACT Jackson-Mudholkar (1979) Q-Residuals (SPE) threshold & Hotelling's T^2.
5. Full Classification Benchmarking (Precision, Recall, F1, False Positive Rate, ARL_0) against ground-truth excursions.
"""

import os
import sqlite3
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

SIM_DIR = os.path.dirname(os.path.abspath(__file__))


class FabSPCEngine:
    def __init__(self, db_path=None):
        self.db_path = db_path if db_path is not None else os.path.join(SIM_DIR, "fab_telemetry.db")

    def load_wafer_aggregates(self, tool_id="ETCH-02", chamber_id="CHB"):
        """
        Aggregates high-frequency sensor records per wafer (Mean, Max, and Within-Wafer Range)
        during main recipe step (STEP_2) using parameterized SQLite queries.
        """
        conn = sqlite3.connect(self.db_path)
        query = """
        SELECT 
            s.wafer_id,
            s.lot_id,
            s.tool_id,
            s.chamber_id,
            MIN(s.timestamp) as start_ts,
            MAX(s.timestamp) as end_ts,
            AVG(s.rf_forward_power) as rf_fwd_mean,
            MAX(s.rf_reflected_power) as rf_ref_max,
            AVG(s.chamber_pressure) as press_mean,
            (MAX(s.chamber_pressure) - MIN(s.chamber_pressure)) as press_range,
            AVG(s.throttle_valve_angle) as throttle_mean,
            AVG(s.process_gas_flow) as gas_mean,
            (MAX(s.process_gas_flow) - MIN(s.process_gas_flow)) as gas_range,
            AVG(s.esc_temperature) as esc_temp_mean,
            AVG(s.bias_voltage) as bias_v_mean,
            AVG(s.backside_he_flow) as he_flow_mean,
            m.post_etch_cd_nm,
            m.defect_count,
            m.is_excursion
        FROM tool_sensors s
        JOIN wafer_metrology m ON s.wafer_id = m.wafer_id
        WHERE s.tool_id = ? AND s.chamber_id = ? AND s.recipe_step = 'STEP_2'
        GROUP BY s.wafer_id, s.lot_id, s.tool_id, s.chamber_id, m.post_etch_cd_nm, m.defect_count, m.is_excursion
        ORDER BY start_ts ASC
        """
        df = pd.read_sql_query(query, conn, params=(tool_id, chamber_id))
        conn.close()
        return df

    def compute_spc_limits(self, series, n_subgroup=5):
        """
        Computes Individuals control limits (CL, +/-1s, +/-2s, +/-3s) AND
        Subgroup X-bar / R chart control limits (n=5 -> A2=0.577, D3=0.0, D4=2.114).
        """
        mean = series.mean()
        std = series.std(ddof=1)
        ucl = mean + 3 * std
        lcl = mean - 3 * std
        uwl = mean + 2 * std
        lwl = mean - 2 * std
        z1_u = mean + 1 * std
        z1_l = mean - 1 * std

        n_full = (len(series) // n_subgroup) * n_subgroup
        subgroups = series.values[:n_full].reshape(-1, n_subgroup)
        xbar_bar = subgroups.mean(axis=1).mean()
        r_bar = (subgroups.max(axis=1) - subgroups.min(axis=1)).mean()
        A2, D3, D4 = 0.577, 0.0, 2.114

        return {
            "mean": mean,
            "std": std,
            "ucl": ucl,
            "lcl": lcl,
            "uwl": uwl,
            "lwl": lwl,
            "z1_u": z1_u,
            "z1_l": z1_l,
            "xbar_bar": xbar_bar,
            "xbar_ucl": xbar_bar + A2 * r_bar,
            "xbar_lcl": xbar_bar - A2 * r_bar,
            "r_bar": r_bar,
            "r_ucl": D4 * r_bar,
            "r_lcl": D3 * r_bar,
        }

    def compute_subgroup_charts(self, series, n_subgroup=5):
        """
        Returns subgroup X-bar means and subgroup Ranges (R) for plotting.
        """
        n_full = (len(series) // n_subgroup) * n_subgroup
        subgroups = series.values[:n_full].reshape(-1, n_subgroup)
        xbar_vals = subgroups.mean(axis=1)
        r_vals = subgroups.max(axis=1) - subgroups.min(axis=1)
        subgroup_indices = np.arange(n_subgroup - 1, n_full, n_subgroup)
        return subgroup_indices, xbar_vals, r_vals

    def evaluate_nelson_rules(self, values, limits):
        """
        Evaluates all 8 Western Electric / Nelson Run Rules on a time-series parameter sequence.
        """
        mean = limits["mean"]
        sigma = limits["std"]
        ucl = limits["ucl"]
        lcl = limits["lcl"]
        uwl = limits["uwl"]
        lwl = limits["lwl"]
        z1_u = limits.get("z1_u", mean + sigma)
        z1_l = limits.get("z1_l", mean - sigma)

        violations = []
        n = len(values)

        for i in range(n):
            v_reasons = []
            val = values[i]

            # Rule 1: 1 point > 3 sigma
            if val > ucl or val < lcl:
                v_reasons.append("Rule 1: >3-sigma")
            # Rule 2: 9 consecutive points on same side of CL
            if i >= 8:
                w = values[i-8:i+1]
                if all(x > mean for x in w) or all(x < mean for x in w):
                    v_reasons.append("Rule 2: 9 same side")
            # Rule 3: 6 consecutive points steadily increasing or decreasing
            if i >= 5:
                w = values[i-5:i+1]
                if all(x < y for x, y in zip(w, w[1:])) or all(x > y for x, y in zip(w, w[1:])):
                    v_reasons.append("Rule 3: 6 trending")
            # Rule 4: 14 consecutive points alternating
            if i >= 13:
                w = values[i-13:i+1]
                diffs = np.diff(w)
                if all(diffs[j] * diffs[j+1] < 0 for j in range(len(diffs) - 1)):
                    v_reasons.append("Rule 4: 14 alternating")
            # Rule 5: 2 of 3 consecutive points > 2 sigma on same side
            if i >= 2:
                w = values[i-2:i+1]
                if sum(x > uwl for x in w) >= 2 or sum(x < lwl for x in w) >= 2:
                    v_reasons.append("Rule 5: 2/3 >2-sigma")
            # Rule 6: 4 of 5 consecutive points > 1 sigma on same side
            if i >= 4:
                w = values[i-4:i+1]
                if sum(x > z1_u for x in w) >= 4 or sum(x < z1_l for x in w) >= 4:
                    v_reasons.append("Rule 6: 4/5 >1-sigma")
            # Rule 7: 15 consecutive points within +/- 1 sigma (Stratification)
            if i >= 14:
                w = values[i-14:i+1]
                if all(z1_l <= x <= z1_u for x in w):
                    v_reasons.append("Rule 7: 15 within 1-sigma")
            # Rule 8: 8 consecutive points outside +/- 1 sigma on both sides (Mixture)
            if i >= 7:
                w = values[i-7:i+1]
                if all(x > z1_u or x < z1_l for x in w) and any(x > mean for x in w) and any(x < mean for x in w):
                    v_reasons.append("Rule 8: 8 mixture")

            violations.append(v_reasons)

        return violations

    def compute_ewma(self, series, lambda_param=0.2, L=3.0, baseline_n=150, reset_indices=None):
        """
        Computes Exponentially Weighted Moving Average (EWMA) using in-control baseline stats.
        Optional reset_indices simulates Preventive Maintenance (PM) state reset (Z_t = mean).
        """
        baseline = series.iloc[:baseline_n]
        mean = baseline.mean()
        std = baseline.std(ddof=1)
        z = np.zeros(len(series))
        ucl_ewma = np.zeros(len(series))
        lcl_ewma = np.zeros(len(series))
        reset_set = set(reset_indices or [])
        last_reset = 0

        for t in range(len(series)):
            if t in reset_set:
                last_reset = t
                prev_z = mean
            else:
                prev_z = mean if t == 0 else z[t - 1]
            z[t] = lambda_param * series.iloc[t] + (1.0 - lambda_param) * prev_z
            eff_step = (t - last_reset) + 1
            factor = np.sqrt((lambda_param / (2.0 - lambda_param)) * (1.0 - (1.0 - lambda_param) ** (2 * eff_step)))
            ucl_ewma[t] = mean + L * std * factor
            lcl_ewma[t] = mean - L * std * factor

        return z, ucl_ewma, lcl_ewma

    def compute_cusum(self, series, k_sigma=0.5, h_sigma=5.0, baseline_n=150, reset_indices=None):
        """
        Computes two-sided Tabular Cumulative Sum (CUSUM) statistics (C+ and C-).
        Optional reset_indices simulates Preventive Maintenance (PM) accumulator reset.
        """
        baseline = series.iloc[:baseline_n]
        mean = baseline.mean()
        std = baseline.std(ddof=1)
        k = k_sigma * std
        h = h_sigma * std

        c_plus = np.zeros(len(series))
        c_minus = np.zeros(len(series))
        reset_set = set(reset_indices or [])

        for t in range(len(series)):
            x_t = series.iloc[t]
            prev_p = 0.0 if (t == 0 or t in reset_set) else c_plus[t - 1]
            prev_m = 0.0 if (t == 0 or t in reset_set) else c_minus[t - 1]
            c_plus[t] = max(0.0, x_t - (mean + k) + prev_p)
            c_minus[t] = max(0.0, (mean - k) - x_t + prev_m)

        return c_plus, c_minus, h

    def fit_multivariate_pca_fdc(self, df, feature_cols, baseline_n=250, n_components=3, alpha=0.01):
        """
        Fits Principal Component Analysis on baseline in-control wafers.
        Computes Hotelling's T^2 (F-distribution limit) AND EXACT Jackson-Mudholkar (1979)
        Q-Residuals (SPE) threshold from the full covariance residual eigenvalues.
        """
        X = df[feature_cols].values
        X_train = X[:baseline_n]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_scaled = scaler.transform(X)

        # Fit full PCA first to extract ALL eigenvalues (model + residual) for exact Jackson-Mudholkar
        pca_full = PCA(n_components=len(feature_cols), svd_solver="full")
        pca_full.fit(X_train_scaled)
        all_eig = pca_full.explained_variance_

        # Retained subspace PCA
        pca = PCA(n_components=n_components, svd_solver="full")
        pca.fit(X_train_scaled)

        scores = pca.transform(X_scaled)
        model_eig = pca.explained_variance_

        # 1. Hotelling's T^2 & F-distribution limit
        T2 = np.sum((scores ** 2) / model_eig, axis=1)
        p = n_components
        n = baseline_n
        t2_limit = (p * (n - 1) * (n + 1) / (n * (n - p))) * stats.f.ppf(1.0 - alpha, p, n - p)

        # 2. Q-Residuals (SPE) & EXACT Jackson-Mudholkar (1979) Limit
        X_reconstructed = pca.inverse_transform(scores)
        Q = np.sum((X_scaled - X_reconstructed) ** 2, axis=1)

        residual_eig = all_eig[n_components:]
        theta1 = np.sum(residual_eig)
        theta2 = np.sum(residual_eig ** 2)
        theta3 = np.sum(residual_eig ** 3)
        h0 = 1.0 - (2.0 * theta1 * theta3) / (3.0 * (theta2 ** 2))
        c_alpha = stats.norm.ppf(1.0 - alpha)
        q_limit = theta1 * (
            (c_alpha * np.sqrt(2.0 * theta2 * (h0 ** 2)) / theta1)
            + 1.0
            + (theta2 * h0 * (h0 - 1.0)) / (theta1 ** 2)
        ) ** (1.0 / h0)

        explained_var_pct = np.sum(pca.explained_variance_ratio_) * 100.0

        return {
            "T2": T2,
            "T2_limit": t2_limit,
            "Q": Q,
            "Q_limit": q_limit,
            "scores": scores,
            "pca": pca,
            "scaler": scaler,
            "X_scaled": X_scaled,
            "X_reconstructed": X_reconstructed,
            "explained_var_pct": explained_var_pct,
            "all_eigenvalues": all_eig
        }

    def isolate_fault_contributors(self, df, feature_cols, target_indices, fdc_results=None, baseline_n=250, top_k=2):
        """
        Attributes Multivariate FDC excursions back to the top contributing physical sensors
        using squared Q-residual error (or baseline z-score shift when available).
        """
        if fdc_results is not None:
            sq_err = (fdc_results["X_scaled"][target_indices] - fdc_results["X_reconstructed"][target_indices]) ** 2
            mean_q_contrib = sq_err.mean(axis=0)
        else:
            mean_q_contrib = np.zeros(len(feature_cols))

        X = df[feature_cols].values
        mu_b = X[:baseline_n].mean(axis=0)
        sd_b = np.where(X[:baseline_n].std(axis=0) > 1e-9, X[:baseline_n].std(axis=0), 1.0)
        z_shift = np.abs((X[target_indices] - mu_b) / sd_b).mean(axis=0)

        order = np.argsort(z_shift)[::-1][:top_k]
        return [(feature_cols[i], round(float(z_shift[i]), 1), round(float(mean_q_contrib[i]), 1)) for i in order]


def compute_classification_metrics(y_true, y_pred):
    """
    Computes Precision, Recall, F1-score, and False Positive Rate against ground-truth excursions.
    """
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1, "fpr": fpr}


def run_spc_analysis():
    print("=" * 70)
    print("2. RUNNING SPC & MULTIVARIATE FDC ANOMALY ENGINE (WITH METRIC AUDIT)")
    print("=" * 70)

    engine = FabSPCEngine()
    df = engine.load_wafer_aggregates(tool_id="ETCH-02", chamber_id="CHB")
    print(f"Loaded {len(df)} processed wafer runs for tool ETCH-02 Chamber B.")

    baseline_n = 250  # First 10 healthy lots (all healthy prior to Lot 139)
    baseline_wafers = df['gas_mean'].iloc[:baseline_n]
    gas_limits = engine.compute_spc_limits(baseline_wafers)

    print(f"\n[SPC Baseline - Cl2 Gas Flow (Individuals & Subgroup n=5 X-bar/R)]:")
    print(f"  Centerline (Mean): {gas_limits['mean']:.2f} sccm")
    print(f"  3-Sigma UCL/LCL:   {gas_limits['ucl']:.2f} / {gas_limits['lcl']:.2f} sccm")
    print(f"  Subgroup X-bar CL: {gas_limits['xbar_bar']:.2f} sccm (UCL={gas_limits['xbar_ucl']:.2f}, LCL={gas_limits['xbar_lcl']:.2f})")
    print(f"  Subgroup R-bar CL: {gas_limits['r_bar']:.2f} sccm (R-UCL={gas_limits['r_ucl']:.2f}, R-LCL={gas_limits['r_lcl']:.2f})")

    # 1. Shewhart Rule 1 (>3 sigma) vs All 8 Nelson Rules
    violations = engine.evaluate_nelson_rules(df['gas_mean'].values, gas_limits)
    rule1_pred = np.array([1 if any("Rule 1:" in r for r in v) else 0 for v in violations])
    nelson_all_pred = np.array([1 if len(v) > 0 else 0 for v in violations])

    # 2. EWMA (lambda=0.2, L=3.3 for tight False Positive control) & CUSUM
    z, ucl_ewma, lcl_ewma = engine.compute_ewma(df['gas_mean'], lambda_param=0.2, L=3.3, baseline_n=baseline_n)
    ewma_pred = ((z > ucl_ewma) | (z < lcl_ewma)).astype(int)

    c_plus, c_minus, h_cusum = engine.compute_cusum(df['gas_mean'], k_sigma=0.5, h_sigma=5.0, baseline_n=baseline_n)
    cusum_pred = ((c_plus > h_cusum) | (c_minus > h_cusum)).astype(int)

    # 3. Multivariate PCA (T^2 & Exact Jackson-Mudholkar Q)
    feature_cols = [
        'rf_fwd_mean', 'rf_ref_max', 'press_mean', 'press_range',
        'throttle_mean', 'gas_mean', 'esc_temp_mean', 'bias_v_mean', 'he_flow_mean'
    ]
    fdc_results = engine.fit_multivariate_pca_fdc(df, feature_cols, baseline_n=baseline_n, n_components=4, alpha=0.01)
    pca_pred = ((fdc_results['T2'] > fdc_results['T2_limit']) | (fdc_results['Q'] > fdc_results['Q_limit'])).astype(int)

    # Compare First Detection on EXC-003 (Starts at index where is_excursion == 1)
    y_true = df['is_excursion'].values
    exc_indices = np.where(y_true == 1)[0]
    exc_start_idx = int(exc_indices[0])
    post_pm_idx = int(exc_indices[-1]) + 1

    # Also compute PM-Reset EWMA & CUSUM (resets state after PM maintenance completes)
    z_pm, ucl_pm, lcl_pm = engine.compute_ewma(
        df['gas_mean'], lambda_param=0.2, L=3.3, baseline_n=baseline_n, reset_indices=[post_pm_idx]
    )
    ewma_pm_pred = ((z_pm > ucl_pm) | (z_pm < lcl_pm)).astype(int)

    cp_pm, cm_pm, h_pm = engine.compute_cusum(
        df['gas_mean'], k_sigma=0.5, h_sigma=5.0, baseline_n=baseline_n, reset_indices=[post_pm_idx]
    )
    cusum_pm_pred = ((cp_pm > h_pm) | (cm_pm > h_pm)).astype(int)

    def first_delay(pred):
        hits = np.where(pred[exc_start_idx:] == 1)[0]
        if len(hits) == 0:
            return "N/A", "N/A"
        d = int(hits[0])
        return d, df.iloc[exc_start_idx + d]['wafer_id']

    d_r1, w_r1 = first_delay(rule1_pred)
    d_nelson, w_nelson = first_delay(nelson_all_pred)
    d_ewma, w_ewma = first_delay(ewma_pred)
    d_cusum, w_cusum = first_delay(cusum_pred)
    d_pca, w_pca = first_delay(pca_pred)

    print(f"\n[EXCURSION EXC-003 DETECTION SPEED AUDIT (Starts at Wafer #{exc_start_idx}, {df.iloc[exc_start_idx]['wafer_id']})]:")
    print(f"  Shewhart 3-Sigma Rule 1 caught drift after: {d_r1} wafers ({w_r1})")
    print(f"  Nelson 8-Rules Combined caught drift after: {d_nelson} wafers ({w_nelson})")
    print(f"  EWMA (lambda=0.2) caught drift after:       {d_ewma} wafers ({w_ewma})")
    print(f"  Tabular CUSUM (k=0.5s, h=5s) caught after:  {d_cusum} wafers ({w_cusum})")
    print(f"  Multivariate PCA caught drift after:        {d_pca} wafers ({w_pca})")

    print(f"\n[GROUND-TRUTH CLASSIFICATION BENCHMARK ON ETCH-02 CHB ({len(df)} Wafers, {int(y_true.sum())} Excursion Wafers)]:")
    pre_exc_slice = slice(0, exc_start_idx)
    for name, pred in [
        ("Shewhart Rule 1 (>3s)", rule1_pred),
        ("Nelson All 8 Run Rules", nelson_all_pred),
        ("EWMA Raw (No PM Reset)", ewma_pred),
        ("EWMA w/ PM Reset (Production)", ewma_pm_pred),
        ("CUSUM w/ PM Reset (Production)", cusum_pm_pred),
        ("Multivariate PCA (T^2 or JM-Q)", pca_pred),
    ]:
        m = compute_classification_metrics(y_true, pred)
        pre_fpr = pred[pre_exc_slice].mean() * 100.0
        print(
            f"  {name:<31} | TP={m['tp']:>3}, FP={m['fp']:>2}, FN={m['fn']:>3} | "
            f"Prec={m['precision']*100:>5.1f}%, Rec={m['recall']*100:>5.1f}%, F1={m['f1']*100:>5.1f}%, "
            f"FPR={m['fpr']*100:>4.2f}% (Pre-EXC: {pre_fpr:>4.2f}%)"
        )

    print(f"\n[PCA Model Diagnostics]:")
    print(f"  Retained Variance (4 PCs / 9 sensors): {fdc_results['explained_var_pct']:.1f}%")
    print(f"  Hotelling's T^2 Limit (99% F-dist):    {fdc_results['T2_limit']:.2f}")
    print(f"  Exact Jackson-Mudholkar Q Limit (99%): {fdc_results['Q_limit']:.2f}")

    # 4. Plant-Wide Multi-Tool FDC Excursion Audit (EXC-001 .. EXC-004 across Etch & PECVD)
    print(f"\n[PLANT-WIDE MULTIVARIATE FDC EXCURSION AUDIT (All 4 Injected Hardware Faults)]:")
    plant_targets = [
        ("EXC-001", "ETCH-01", "CHB", "RF Match Arc"),
        ("EXC-002", "PECVD-01", "CHA", "Throttle Servo Hunt"),
        ("EXC-003", "ETCH-02", "CHB", "MFC Cl2 Drift"),
        ("EXC-004", "PECVD-01", "CHB", "ESC He Seal Leak"),
    ]
    for exc_id, tool, ch, desc in plant_targets:
        df_c = engine.load_wafer_aggregates(tool_id=tool, chamber_id=ch)
        y_c = df_c['is_excursion'].values
        exc_pos = np.where(y_c == 1)[0]
        b_n = min(250, int(exc_pos[0]))
        res_c = engine.fit_multivariate_pca_fdc(df_c, feature_cols, baseline_n=b_n, n_components=4, alpha=0.01)
        pred_c = ((res_c['T2'] > res_c['T2_limit']) | (res_c['Q'] > res_c['Q_limit'])).astype(int)
        mc = compute_classification_metrics(y_c, pred_c)
        culprits = engine.isolate_fault_contributors(df_c, feature_cols, exc_pos, fdc_results=res_c, baseline_n=b_n, top_k=2)
        culprit_str = ", ".join(f"{name} ({zs:.1f}s)" for name, zs, _ in culprits)
        print(
            f"  {exc_id} [{tool} {ch} | {desc:<19}] | Rec={mc['recall']*100:>5.1f}% ({mc['tp']}/{len(exc_pos)}) "
            f"| FPR={mc['fpr']*100:>4.2f}% | Auto-Isolated: {culprit_str}"
        )

    return df, gas_limits, violations, z, ucl_ewma, lcl_ewma, fdc_results


if __name__ == "__main__":
    run_spc_analysis()
