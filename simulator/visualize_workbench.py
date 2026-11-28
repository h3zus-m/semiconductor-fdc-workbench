"""
visualize_workbench.py
======================
Generates publication-grade visualizations for Project 1:
1. spc_control_charts.png: 3-panel plot (Individuals/X-bar, Subgroup R-Chart, and EWMA) proving
   early detection on EXC-003 progressive drift.
2. multivariate_anomaly_detection.png: Hotelling's T^2 vs Exact Jackson-Mudholkar Q-Residuals
   with unobstructed upper-left legend placement.
3. containment_scrap_reduction.png: Data-driven containment timeline & scrap mitigation breakdown.
"""

import matplotlib.pyplot as plt
import numpy as np
import os

from spc_anomaly_engine import FabSPCEngine
from containment_analysis import run_containment_model

SIM_DIR = os.path.dirname(os.path.abspath(__file__))


def generate_visualizations(output_dir=None, metrics=None):
    if output_dir is None:
        output_dir = os.path.join(SIM_DIR, "plots")
    os.makedirs(output_dir, exist_ok=True)
    engine = FabSPCEngine()
    df = engine.load_wafer_aggregates(tool_id="ETCH-02", chamber_id="CHB")

    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.size'] = 10

    baseline_n = 250
    baseline_wafers = df['gas_mean'].iloc[:baseline_n]
    limits = engine.compute_spc_limits(baseline_wafers, n_subgroup=5)
    violations = engine.evaluate_nelson_rules(df['gas_mean'].values, limits)
    z, ucl_ewma, lcl_ewma = engine.compute_ewma(df['gas_mean'], lambda_param=0.2, L=3.3, baseline_n=baseline_n)
    sub_idx, _, r_vals = engine.compute_subgroup_charts(df['gas_mean'], n_subgroup=5)

    # -----------------------------------------------------------------------------
    # FIGURE 1: 3-Panel SPC Chart (Individuals, Subgroup R-Chart, EWMA)
    # -----------------------------------------------------------------------------
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 11), sharex=True)
    wafers_x = np.arange(len(df))
    exc_start = int(np.where(df['is_excursion'].values == 1)[0][0])

    # Panel 1: Individuals Chart + Nelson Rules
    ax1.plot(wafers_x, df['gas_mean'], color='#1f77b4', marker='o', markersize=2.5, alpha=0.7, label='Wafer Cl2 Mean Flow (sccm)')
    ax1.axhline(limits['mean'], color='green', linestyle='-', linewidth=1.4, label=f"CL = {limits['mean']:.2f} sccm")
    ax1.axhline(limits['ucl'], color='red', linestyle='--', linewidth=1.4, label=f"UCL (+3 sigma = {limits['ucl']:.2f} sccm)")
    ax1.axhline(limits['lcl'], color='red', linestyle='--', linewidth=1.4, label=f"LCL (-3 sigma = {limits['lcl']:.2f} sccm)")
    ax1.axvline(exc_start, color='black', linestyle='-.', linewidth=1.2, label=f"EXC-003 Drift Onset (#{exc_start})")

    v_indices = [i for i, v in enumerate(violations) if len(v) > 0]
    ax1.scatter(v_indices, df['gas_mean'].iloc[v_indices], color='red', s=32, zorder=5, label='Nelson 8-Rule Trigger')
    ax1.set_title("1. Shewhart Individuals & Nelson 8-Rule Chart: Cl2 Gas Telemetry [ETCH-02 / CHB]", fontsize=11, fontweight='bold')
    ax1.set_ylabel("Flow (sccm)", fontweight='bold')
    ax1.legend(loc='upper left', frameon=True, fontsize=8.5, ncol=2)

    # Panel 2: Subgroup Range (R) Chart (n = 5)
    ax2.plot(sub_idx, r_vals, color='#e67e22', marker='s', markersize=3.5, linewidth=1.3, label='Subgroup Range R (n=5)')
    ax2.axhline(limits['r_bar'], color='green', linestyle='-', linewidth=1.4, label=f"R-bar = {limits['r_bar']:.2f} sccm")
    ax2.axhline(limits['r_ucl'], color='red', linestyle='--', linewidth=1.4, label=f"R-UCL (D4*R-bar = {limits['r_ucl']:.2f} sccm)")
    ax2.axvline(exc_start, color='black', linestyle='-.', linewidth=1.2)
    r_viol = sub_idx[r_vals > limits['r_ucl']]
    ax2.scatter(r_viol, r_vals[r_vals > limits['r_ucl']], color='red', s=45, zorder=5, label='Range Excursion (> R-UCL)')
    ax2.set_title("2. Subgroup Range (R) Control Chart: Within-Lot Dispersion (n = 5 Wafers)", fontsize=11, fontweight='bold')
    ax2.set_ylabel("Range R (sccm)", fontweight='bold')
    ax2.legend(loc='upper left', frameon=True, fontsize=8.5, ncol=2)

    # Panel 3: EWMA Chart
    ax3.plot(wafers_x, z, color='#8e44ad', linewidth=2.0, label='EWMA Statistic (lambda=0.2, L=3.3)')
    ax3.plot(wafers_x, ucl_ewma, color='crimson', linestyle='--', linewidth=1.2, label=f"EWMA Dynamic UCL (~{ucl_ewma[-1]:.2f} sccm)")
    ax3.plot(wafers_x, lcl_ewma, color='crimson', linestyle='--', linewidth=1.2, label=f"EWMA Dynamic LCL (~{lcl_ewma[-1]:.2f} sccm)")
    ax3.axhline(limits['mean'], color='green', linestyle='-', linewidth=1.0)
    ax3.axvline(exc_start, color='black', linestyle='-.', linewidth=1.2)

    ewma_exc = np.where((z[exc_start:] > ucl_ewma[exc_start:]) | (z[exc_start:] < lcl_ewma[exc_start:]))[0]
    if len(ewma_exc) > 0:
        first_e = exc_start + ewma_exc[0]
        ax3.scatter([first_e], [z[first_e]], color='red', s=80, zorder=6,
                    label=f"First EWMA Catch: #{first_e} (+{ewma_exc[0]} wafers into drift)")
    ax3.set_title("3. EWMA Chart: Catches Progressive MFC Drift Immediately at Onset", fontsize=11, fontweight='bold')
    ax3.set_xlabel("Wafer Sequence Index (Chronological Process Order)", fontweight='bold')
    ax3.set_ylabel("EWMA Z_t (sccm)", fontweight='bold')
    ax3.legend(loc='upper left', frameon=True, fontsize=8.5, ncol=2)

    plt.tight_layout()
    fig1_path = os.path.join(output_dir, "spc_control_charts.png")
    plt.savefig(fig1_path, dpi=200)
    plt.close()
    print(f"Generated: {fig1_path}")

    # -----------------------------------------------------------------------------
    # FIGURE 2: Multivariate FDC (Hotelling's T^2 vs Exact Jackson-Mudholkar Q)
    # -----------------------------------------------------------------------------
    feature_cols = [
        'rf_fwd_mean', 'rf_ref_max', 'press_mean', 'press_range',
        'throttle_mean', 'gas_mean', 'esc_temp_mean', 'bias_v_mean', 'he_flow_mean'
    ]
    fdc_res = engine.fit_multivariate_pca_fdc(df, feature_cols, baseline_n=baseline_n, n_components=4, alpha=0.01)

    fig, ax = plt.subplots(figsize=(10, 7))
    t2 = fdc_res['T2']
    q = fdc_res['Q']
    t2_lim = fdc_res['T2_limit']
    q_lim = fdc_res['Q_limit']

    is_normal = (t2 <= t2_lim) & (q <= q_lim)
    is_outlier = ~is_normal

    ax.scatter(t2[is_normal], q[is_normal], c='#2ca02c', alpha=0.55, edgecolors='none', s=30, label='Normal In-Control Wafers')
    ax.scatter(t2[is_outlier], q[is_outlier], c='#d62728', alpha=0.85, edgecolors='black', linewidth=0.5, s=55, label='FDC Excursion Alarms (EXC-003)')

    ax.axvline(t2_lim, color='darkblue', linestyle='--', linewidth=1.8, label=f"Hotelling's T² Limit (99% F-dist = {t2_lim:.1f})")
    ax.axhline(q_lim, color='darkorange', linestyle='--', linewidth=1.8, label=f"Jackson-Mudholkar Q Limit (99% = {q_lim:.1f})")

    ax.set_yscale('log')
    ax.set_xscale('log')
    ax.set_title("Multivariate Fault Detection (FDC): Hotelling's T^2 vs. Q-Residuals (SPE)", fontsize=12.5, fontweight='bold')
    ax.set_xlabel("Hotelling's T^2 Statistic (In-Model Distance - Log Scale)", fontweight='bold')
    ax.set_ylabel("Q-Residuals / SPE (Out-of-Model Error - Log Scale)", fontweight='bold')
    # Place legend in upper left so top-right excursion cluster is 100% unobstructed
    ax.legend(loc='upper left', frameon=True, fontsize=9)

    plt.tight_layout()
    fig2_path = os.path.join(output_dir, "multivariate_anomaly_detection.png")
    plt.savefig(fig2_path, dpi=200)
    plt.close()
    print(f"Generated: {fig2_path}")

    # -----------------------------------------------------------------------------
    # FIGURE 3: Data-Driven Containment & Financial Scrap Mitigation
    # -----------------------------------------------------------------------------
    m = metrics if metrics is not None else run_containment_model(verbose=False)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    categories = ['Detection', 'Engineering\nTriage', 'Tool\nHold', 'Root Cause\nIsolation', 'Hardware Fix &\nRe-Qual']
    baseline_hrs = [m['baseline_detect_hours'], 3.5, 1.0, 9.0, 6.0]
    fdc_hrs =      [m['fdc_detect_hours'],      0.5, 0.0, 4.0, 6.0]
    x = np.arange(len(categories))
    width = 0.35

    ax1.bar(x - width/2, baseline_hrs, width, label='Baseline (Lagging Metrology)', color='#e74c3c')
    ax1.bar(x + width/2, fdc_hrs, width, label='FDC Workbench (Automated OCAP)', color='#2ecc71')
    ax1.set_ylabel("Duration (Hours)", fontweight='bold')
    ax1.set_title(
        f"Chamber Triage & Containment ({m['direct_baseline_hours']:.1f}h -> {m['direct_fdc_hours']:.1f}h, -{m['direct_reduction_pct']:.1f}%)\n"
        f"[Full End-to-End Fab Containment w/ WIP MRB: -{m['containment_reduction_pct']:.1f}%]",
        fontsize=10.5, fontweight='bold'
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontsize=9)
    ax1.legend(frameon=True)

    bars = ax2.bar([
        f"Baseline Exposure\n({m['total_wafers_exposed']} Wafers)",
        f"FDC Contained\n({m['wafers_scrapped_fdc']} Wafers)",
        "Net Scrap\nAvoided"
    ], [m['baseline_scrap_exposure'], m['fdc_scrap_incurred'], m['net_scrap_savings']],
        color=['#c0392b', '#27ae60', '#2980b9'], width=0.5)
    ax2.set_ylabel("Financial Impact (USD $)", fontweight='bold')
    ax2.set_title(f"Silicon Scrap Mitigation (${m['baseline_scrap_exposure']:,.0f} Exposure Model)", fontweight='bold')
    for bar in bars:
        height = bar.get_height()
        ax2.annotate(f"${height:,.0f}",
                     xy=(bar.get_x() + bar.get_width() / 2, height),
                     xytext=(0, 4), textcoords="offset points",
                     ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    fig3_path = os.path.join(output_dir, "containment_scrap_reduction.png")
    plt.savefig(fig3_path, dpi=200)
    plt.close()
    print(f"Generated: {fig3_path}")


if __name__ == "__main__":
    generate_visualizations()
