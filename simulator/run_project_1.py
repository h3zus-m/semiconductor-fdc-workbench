"""
run_project_1.py
================
Executes Semiconductor Fab Excursion Detection & FDC Yield Workbench end-to-end:
1. Generates 180,000+ sensor records into SQLite fab_telemetry.db
2. Executes real-time SPC rules (X-bar, R, Nelson 8-Rules, EWMA, CUSUM) and Multivariate FDC (T^2 & Q)
3. Evaluates excursion containment timeline and scrap reduction ($460K exposure model)
4. Exports publication-grade visualization plots into simulator/plots/
"""

import time

from generate_fab_telemetry import generate_telemetry_dataset
from spc_anomaly_engine import run_spc_analysis
from containment_analysis import run_containment_model
from visualize_workbench import generate_visualizations


def main():
    start_total = time.time()
    print("=" * 80)
    print("SEMICONDUCTOR FAB EXCURSION DETECTION & FDC YIELD WORKBENCH")
    print("Author: Harsh Nileshkumar Mistry")
    print("=" * 80)

    # Step 1: Telemetry Dataset Generation
    generate_telemetry_dataset()

    # Step 2: SPC & Anomaly Engine
    run_spc_analysis()

    # Step 3: Containment & Scrap Modeling
    metrics = run_containment_model()

    # Step 4: Visualizations (reuse metrics so Section 3 is not re-printed)
    print("\n" + "=" * 70)
    print("4. GENERATING PUBLICATION-GRADE VISUALIZATION PLOTS")
    print("=" * 70)
    generate_visualizations(metrics=metrics)

    elapsed = time.time() - start_total
    print("\n" + "=" * 80)
    print(f"SIMULATION BENCHMARK COMPLETE IN {elapsed:.2f} SECONDS!")
    print("Verified Outcomes:")
    print("  - Total Processed Sensor Records: 180,000+ in simulator/fab_telemetry.db")
    print(f"  - Chamber Triage Reduction (Phases 1-5): {metrics['direct_reduction_pct']:.1f}% ({metrics['direct_baseline_hours']:.1f}h -> {metrics['direct_fdc_hours']:.1f}h)")
    print(f"  - End-to-End Fab Containment Reduction:  {metrics['containment_reduction_pct']:.1f}%")
    print(f"  - Modeled Silicon Scrap Avoidance:       ${metrics['net_scrap_savings']:,.2f}")
    print("  - Output Plots Exported in: simulator/plots/")
    print("=" * 80)


if __name__ == "__main__":
    main()
