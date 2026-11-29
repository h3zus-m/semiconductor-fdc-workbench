"""
test_fdc_workbench.py
=====================
Automated unit and integration verification suite for:
- All 8 Nelson / Western Electric SPC Run Rules
- EWMA and Tabular CUSUM math & Preventive Maintenance (PM) reset behavior
- Multivariate PCA (Hotelling's T^2 & Jackson-Mudholkar Q) + fault attribution
- SQLite telemetry database schema, physical bounds, and containment math invariants
- Real SECOM dataset integrity & repository hygiene
"""

import os
import re
import sqlite3
import sys
import unittest
import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM_DIR = os.path.join(REPO_ROOT, "simulator")
if SIM_DIR not in sys.path:
    sys.path.insert(0, SIM_DIR)

from spc_anomaly_engine import FabSPCEngine, compute_classification_metrics
from containment_analysis import run_containment_model


class TestFDCWorkbench(unittest.TestCase):
    def setUp(self):
        self.engine = FabSPCEngine()
        self.baseline_limits = {
            "mean": 100.0,
            "std": 1.0,
            "ucl": 103.0,
            "lcl": 97.0,
            "uwl": 102.0,
            "lwl": 98.0,
            "z1_u": 101.0,
            "z1_l": 99.0,
        }

    def test_nelson_all_8_rules(self):
        """Each of the 8 Nelson Run Rules must trigger on its canonical violation pattern."""
        # Safe repeating pattern designed to trigger zero of rules 1..8
        safe_cycle = [100.4, 100.4, 98.8, 99.6, 101.2, 100.2, 99.5, 98.8] * 4
        safe_violations = self.engine.evaluate_nelson_rules(safe_cycle, self.baseline_limits)
        self.assertTrue(all(len(v) == 0 for v in safe_violations), f"Unexpected safe violations: {safe_violations}")

        # Rule 1: 1 point > 3 sigma
        r1 = self.engine.evaluate_nelson_rules([100.0, 103.5], self.baseline_limits)
        self.assertIn("Rule 1: >3-sigma", r1[-1])

        # Rule 2: 9 consecutive points on same side of centerline
        r2 = self.engine.evaluate_nelson_rules([100.2] * 9, self.baseline_limits)
        self.assertIn("Rule 2: 9 same side", r2[-1])

        # Rule 3: 6 points steadily increasing
        r3 = self.engine.evaluate_nelson_rules([99.5, 99.8, 100.1, 100.4, 100.7, 101.0], self.baseline_limits)
        self.assertIn("Rule 3: 6 trending", r3[-1])

        # Rule 4: 14 points strictly alternating up/down
        alt = [100.5 if i % 2 == 0 else 99.5 for i in range(14)]
        r4 = self.engine.evaluate_nelson_rules(alt, self.baseline_limits)
        self.assertIn("Rule 4: 14 alternating", r4[-1])

        # Rule 5: 2 of 3 points > 2 sigma on same side
        r5 = self.engine.evaluate_nelson_rules([102.3, 100.0, 102.2], self.baseline_limits)
        self.assertIn("Rule 5: 2/3 >2-sigma", r5[-1])

        # Rule 6: 4 of 5 points > 1 sigma on same side
        r6 = self.engine.evaluate_nelson_rules([101.3, 101.2, 100.3, 101.4, 101.5], self.baseline_limits)
        self.assertIn("Rule 6: 4/5 >1-sigma", r6[-1])

        # Rule 7: 15 consecutive points tightly stratified within +/- 1 sigma
        r7 = self.engine.evaluate_nelson_rules([100.1 if i % 2 == 0 else 99.9 for i in range(15)], self.baseline_limits)
        self.assertIn("Rule 7: 15 within 1-sigma", r7[-1])

        # Rule 8: 8 consecutive points outside +/- 1 sigma on both sides (mixture)
        mix = [101.4, 98.6, 101.5, 98.5, 101.4, 98.6, 101.5, 98.5]
        r8 = self.engine.evaluate_nelson_rules(mix, self.baseline_limits)
        self.assertIn("Rule 8: 8 mixture", r8[-1])

    def test_ewma_cusum_and_pm_reset(self):
        """EWMA and CUSUM must detect small shifts and immediately clear memory upon PM reset."""
        rng = np.random.default_rng(7)
        baseline = rng.normal(150.0, 0.35, 100)
        shift = np.full(25, 152.0)
        recovered = np.full(15, 150.0)
        series = pd.Series(np.concatenate([baseline, shift, recovered]))

        z_raw, ucl_raw, _ = self.engine.compute_ewma(series, lambda_param=0.2, L=3.3, baseline_n=100)
        z_pm, ucl_pm, _ = self.engine.compute_ewma(series, lambda_param=0.2, L=3.3, baseline_n=100, reset_indices=[125])

        self.assertGreater(z_raw[124], ucl_raw[124])
        # Without PM reset, Z[125] still exceeds UCL due to leftover memory; with PM reset it recovers immediately
        self.assertGreater(z_raw[125], ucl_raw[125])
        self.assertLess(z_pm[125], ucl_pm[125])

        cp, cm, h = self.engine.compute_cusum(series, k_sigma=0.5, h_sigma=5.0, baseline_n=100, reset_indices=[125])
        self.assertGreater(cp[124], h)
        self.assertEqual(cp[125], 0.0)
        self.assertLess(cm[125], h)

    def test_plant_wide_pca_and_fault_attribution(self):
        """Multivariate PCA must catch all 4 injected excursions and isolate the right physical sensors."""
        feats = [
            "rf_fwd_mean", "rf_ref_max", "press_mean", "press_range",
            "throttle_mean", "gas_mean", "esc_temp_mean", "bias_v_mean", "he_flow_mean",
        ]
        expected = [
            ("ETCH-01", "CHB", "rf_ref_max"),
            ("PECVD-01", "CHA", "throttle_mean"),
            ("ETCH-02", "CHB", "gas_mean"),
            ("PECVD-01", "CHB", "esc_temp_mean"),
        ]
        for tool, ch, expected_top_sensor in expected:
            df = self.engine.load_wafer_aggregates(tool_id=tool, chamber_id=ch)
            exc_pos = np.where(df["is_excursion"].values == 1)[0]
            b_n = min(250, int(exc_pos[0]))
            res = self.engine.fit_multivariate_pca_fdc(df, feats, baseline_n=b_n, n_components=4, alpha=0.01)
            preds = ((res["T2"] > res["T2_limit"]) | (res["Q"] > res["Q_limit"])).astype(int)
            metrics = compute_classification_metrics(df["is_excursion"].values, preds)
            self.assertGreaterEqual(metrics["recall"], 0.85, f"Low recall on {tool} {ch}: {metrics}")
            culprits = self.engine.isolate_fault_contributors(df, feats, exc_pos, fdc_results=res, baseline_n=b_n, top_k=2)
            self.assertEqual(culprits[0][0], expected_top_sensor, f"Wrong culprit on {tool} {ch}: {culprits}")

    def test_db_schema_physics_and_containment_math(self):
        """Verify 180k SQLite rows, physical bounds, and exact arithmetic in containment modeling."""
        db_path = os.path.join(SIM_DIR, "fab_telemetry.db")
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        n_sensors = cur.execute("SELECT COUNT(*) FROM tool_sensors").fetchone()[0]
        n_wafers = cur.execute("SELECT COUNT(*) FROM wafer_metrology").fetchone()[0]
        n_exc = cur.execute("SELECT COUNT(*) FROM excursion_events").fetchone()[0]
        bounds = cur.execute(
            "SELECT MIN(throttle_valve_angle), MAX(throttle_valve_angle), MIN(rf_reflected_power) FROM tool_sensors"
        ).fetchone()
        conn.close()

        self.assertEqual(n_sensors, 180000)
        self.assertEqual(n_wafers, 5000)
        self.assertEqual(n_exc, 4)
        self.assertGreaterEqual(bounds[0], 5.0)
        self.assertLessEqual(bounds[1], 88.0)
        self.assertGreaterEqual(bounds[2], 0.0)

        m = run_containment_model(db_path=db_path, verbose=False)
        self.assertEqual(m["wafers_scrapped_fdc"] + m["wafers_saved"], m["total_wafers_exposed"])
        self.assertAlmostEqual(m["direct_baseline_hours"], 38.0, places=5)
        self.assertAlmostEqual(m["direct_fdc_hours"], 11.2, places=5)
        self.assertAlmostEqual(m["baseline_scrap_exposure"] - m["fdc_scrap_incurred"], m["net_scrap_savings"], places=2)

    def test_expected_visualizations_exist(self):
        """Verify all 9 documented SECOM and simulator visualization artifacts exist and are non-empty."""
        expected_plots = [
            os.path.join(REPO_ROOT, "plots", "secom_spc_top_sensor.png"),
            os.path.join(REPO_ROOT, "plots", "secom_pca_t2_vs_q.png"),
            os.path.join(REPO_ROOT, "plots", "secom_smart_fdc_results.png"),
            os.path.join(REPO_ROOT, "plots", "secom_smart_fdc_wafer_separation.png"),
            os.path.join(SIM_DIR, "plots", "spc_control_charts.png"),
            os.path.join(SIM_DIR, "plots", "multivariate_anomaly_detection.png"),
            os.path.join(SIM_DIR, "plots", "containment_scrap_reduction.png"),
            os.path.join(SIM_DIR, "plots", "plant_wide_fault_isolation.png"),
            os.path.join(SIM_DIR, "plots", "ewma_microdrift_comparison.png"),
        ]
        for path in expected_plots:
            self.assertTrue(os.path.isfile(path), f"Missing chart file: {path}")
            self.assertGreater(os.path.getsize(path), 10000, f"Empty/corrupt chart file: {path}")

    def test_secom_integrity_and_repo_hygiene(self):
        """Verify SECOM clean CSV integrity, monotonic timestamps, and zero confidential/em-dash leaks."""
        clean_x = pd.read_csv(os.path.join(REPO_ROOT, "data", "secom", "clean_sensors.csv"))
        clean_y = pd.read_csv(os.path.join(REPO_ROOT, "data", "secom", "clean_labels.csv"))
        self.assertEqual(len(clean_x), 1567)
        self.assertEqual(len(clean_y), 1567)
        self.assertEqual(int(clean_x.isna().sum().sum()), 0)

        ts = pd.to_datetime(clean_y["Timestamp"], dayfirst=True)
        self.assertEqual(int((ts.diff().dropna() < pd.Timedelta(0)).sum()), 0)

        forbidden_tokens = [
            "mic" + "ron",
            "m" + "tv",
            "fab" + "-6",
            "fab" + "_6",
            "can" + "didate",
            "inter" + "view",
            "\u2014",
            "\u2013",
        ]
        forbidden = re.compile("|".join(forbidden_tokens), re.IGNORECASE)
        for root, dirs, files in os.walk(REPO_ROOT):
            dirs[:] = [d for d in dirs if d not in (".git", "__pycache__")]
            for fname in files:
                if fname.endswith((".py", ".md", ".txt")):
                    fpath = os.path.join(root, fname)
                    with open(fpath, "r", encoding="utf-8") as f:
                        content = f.read()
                    match = forbidden.search(content)
                    self.assertIsNone(match, f"Forbidden token in {fpath}: {match.group(0) if match else ''}")


if __name__ == "__main__":
    unittest.main()
