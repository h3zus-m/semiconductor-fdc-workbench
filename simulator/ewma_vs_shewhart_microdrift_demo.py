"""
ewma_vs_shewhart_microdrift_demo.py
===================================
Demonstrates from First Principles WHY semiconductor fabs use EWMA alongside
Shewhart X-bar control charts.

Scenario:
- Healthy baseline: Cl2 gas flow = 150.0 sccm, normal wafer-to-wafer noise sigma = 0.35 sccm.
- At Wafer #150, a subtle 1-sigma (+0.35 sccm) Mass Flow Controller (MFC) calibration drift begins.
- Shewhart X-bar (+/- 3-sigma limits = 148.95 to 151.05 sccm) stays mostly blind for ~40+ wafers!
- EWMA (lambda=0.2, L=3.0) filters out single-wafer random bounce and catches the 1-sigma creep rapidly!
"""

import numpy as np
import matplotlib.pyplot as plt
import os

SIM_DIR = os.path.dirname(os.path.abspath(__file__))

def run_microdrift_comparison():
    np.random.seed(123)
    n_baseline = 150
    n_drift = 100
    n_total = n_baseline + n_drift

    mu_0 = 150.0
    sigma_0 = 0.35

    # Baseline healthy wafers (indices 0..149) + subtle 1.0-sigma creep (+0.35 sccm) from index 150 onward
    baseline_data = np.random.normal(mu_0, sigma_0, n_baseline)
    drift_data = np.random.normal(mu_0 + 0.35, sigma_0, n_drift)
    data = np.concatenate([baseline_data, drift_data])

    # Shewhart 3-sigma limits computed from healthy baseline
    ucl_shewhart = mu_0 + 3.0 * sigma_0
    lcl_shewhart = mu_0 - 3.0 * sigma_0
    shewhart_alarms = np.where((data > ucl_shewhart) | (data < lcl_shewhart))[0]
    shewhart_after_drift = shewhart_alarms[shewhart_alarms >= n_baseline]

    # EWMA (lambda=0.2, L=3.0)
    lam = 0.2
    L = 3.0
    z = np.zeros(n_total)
    ucl_ewma = np.zeros(n_total)
    lcl_ewma = np.zeros(n_total)

    for t in range(n_total):
        prev_z = mu_0 if t == 0 else z[t - 1]
        z[t] = lam * data[t] + (1.0 - lam) * prev_z
        factor = np.sqrt((lam / (2.0 - lam)) * (1.0 - (1.0 - lam) ** (2 * (t + 1))))
        ucl_ewma[t] = mu_0 + L * sigma_0 * factor
        lcl_ewma[t] = mu_0 - L * sigma_0 * factor

    ewma_alarms = np.where((z > ucl_ewma) | (z < lcl_ewma))[0]
    ewma_after_drift = ewma_alarms[ewma_alarms >= n_baseline]

    print("=" * 70)
    print("SHEWHART X-BAR vs. EWMA ON A SUBTLE 1-SIGMA (+0.35 sccm) DRIFT")
    print("=" * 70)
    print(f"Drift begins at Wafer #{n_baseline} (shift = +0.35 sccm = +1.0 sigma)")
    if len(shewhart_after_drift) > 0:
        print(f"Shewhart 3-sigma FIRST caught drift at Wafer #{shewhart_after_drift[0]} "
              f"(Delay: {shewhart_after_drift[0] - n_baseline} wafers!)")
    else:
        print("Shewhart 3-sigma NEVER caught the drift within 100 wafers!")

    if len(ewma_after_drift) > 0:
        print(f"EWMA (lambda=0.2) FIRST caught drift at Wafer #{ewma_after_drift[0]} "
              f"(Delay: {ewma_after_drift[0] - n_baseline} wafers!)")

    # Plot side-by-side comparison
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    x = np.arange(n_total)

    # Top: Shewhart X-bar
    ax1.plot(x, data, color='#1f77b4', marker='o', markersize=3.5, alpha=0.75, label='Raw Wafer Cl2 Flow (sccm)')
    ax1.axhline(mu_0, color='green', linewidth=1.5, label=f'Centerline ({mu_0:.1f} sccm)')
    ax1.axhline(ucl_shewhart, color='red', linestyle='--', linewidth=1.5, label=f'Shewhart UCL (+3σ = {ucl_shewhart:.2f} sccm)')
    ax1.axhline(lcl_shewhart, color='red', linestyle='--', linewidth=1.5, label=f'Shewhart LCL (-3σ = {lcl_shewhart:.2f} sccm)')
    ax1.axvline(n_baseline, color='black', linestyle='-.', linewidth=1.5, label='1σ Drift Starts (Wafer #150)')
    if len(shewhart_after_drift) > 0:
        ax1.scatter(shewhart_after_drift, data[shewhart_after_drift], color='red', s=65, zorder=5,
                    label=f'Shewhart Alarm (First at #{shewhart_after_drift[0]})')
    ax1.set_title("Shewhart Chart (3-Sigma Limits): Struggles to Spot a Small +0.35 sccm (1-Sigma) Creep", fontsize=12, fontweight='bold')
    ax1.set_ylabel("Gas Flow (sccm)", fontweight='bold')
    ax1.legend(loc='upper left', frameon=True, fontsize=9)

    # Bottom: EWMA
    ax2.plot(x, z, color='#8e44ad', linewidth=2.2, label='EWMA Smoothed Line (20% New + 80% History)')
    ax2.plot(x, ucl_ewma, color='crimson', linestyle='--', linewidth=1.5, label=f'EWMA Dynamic UCL (~{ucl_ewma[-1]:.2f} sccm)')
    ax2.plot(x, lcl_ewma, color='crimson', linestyle='--', linewidth=1.5, label=f'EWMA Dynamic LCL (~{lcl_ewma[-1]:.2f} sccm)')
    ax2.axhline(mu_0, color='green', linewidth=1.2)
    ax2.axvline(n_baseline, color='black', linestyle='-.', linewidth=1.5, label='1-Sigma Drift Starts (Wafer #150)')
    if len(ewma_after_drift) > 0:
        ax2.scatter(ewma_after_drift[0], z[ewma_after_drift[0]], color='red', s=90, zorder=6,
                    label=f'FIRST EWMA Alarm (#{ewma_after_drift[0]}: Caught Fast!)')
    ax2.set_title("EWMA Chart (lambda = 0.2): Filters Random Bounce & Catches +1-Sigma Creep Rapidly", fontsize=12, fontweight='bold')
    ax2.set_xlabel("Wafer Number (Process Sequence)", fontweight='bold')
    ax2.set_ylabel("EWMA Value (sccm)", fontweight='bold')
    ax2.legend(loc='upper left', frameon=True, fontsize=9)

    plt.tight_layout()
    plots_dir = os.path.join(SIM_DIR, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    out_path = os.path.join(plots_dir, "ewma_microdrift_comparison.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved visual proof: {out_path}")

if __name__ == "__main__":
    run_microdrift_comparison()
