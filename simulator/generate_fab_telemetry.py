"""
generate_fab_telemetry.py
=========================
Simulates physically coupled high-frequency sensor telemetry (180,000 records)
and wafer metrology for semiconductor plasma etch and PECVD toolsets.

Toolsets:
- ETCH-01 (Chamber A, Chamber B)
- ETCH-02 (Chamber A, Chamber B)
- PECVD-01 (Chamber A, Chamber B)

Physical Coupling Modeled:
- Plasma conductance: chamber pressure scales with gas flow and inverse throttle opening.
- RF self-bias coupling: DC bias scales proportionally with RF forward power.
- Thermal equilibrium: ESC chuck temperature rises slightly with RF heating and drops with backside He cooling.
- All throttle angles bounded strictly within physical [5 deg, 88 deg] limits.

Injected Process Excursions (Strict Chronological Order):
1. EXC-001 (Lot 75, ETCH-01 CHB): RF Matching Network Capacitor Arc -> Reflected power spikes, bias instability
2. EXC-002 (Lot 110, PECVD-01 CHA): Pendulum Throttle Valve Servo Hunting -> Pressure & throttle oscillation
3. EXC-003 (Lots 139..181 on ETCH-02 CHB, 8 consecutive chamber lots = 200 wafers):
   Progressive MFC Cl2 Calibration Drift (+0.55 sccm subtle onset -> +10.5 sccm severe blowout)
4. EXC-004 (Lot 185, PECVD-01 CHB): ESC Backside Helium Seal Degradation -> He leak & thermal runaway
"""

import sqlite3
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os


SIM_DIR = os.path.dirname(os.path.abspath(__file__))


def generate_telemetry_dataset(db_path=None, target_records=180000):
    if db_path is None:
        db_path = os.path.join(SIM_DIR, "fab_telemetry.db")
    print("=" * 70)
    print("1. GENERATING PHYSICALLY COUPLED FAB TELEMETRY & METROLOGY DATASET")
    print(f"Target records: {target_records:,} across Etch & Deposition toolsets")
    print("=" * 70)

    np.random.seed(42)
    start_time = datetime(2026, 5, 1, 8, 0, 0)

    tools = [
        {"tool_id": "ETCH-01", "type": "ETCH", "chambers": ["CHA", "CHB"]},
        {"tool_id": "ETCH-02", "type": "ETCH", "chambers": ["CHA", "CHB"]},
        {"tool_id": "PECVD-01", "type": "DEP", "chambers": ["CHA", "CHB"]},
    ]

    total_lots = 200
    wafers_per_lot = 25
    steps_per_wafer = 3
    samples_per_step = 12

    # 8 consecutive ETCH-02 CHB lots (lot_idx % 6 == 1) starting at Lot 139:
    mfc_drift_lots = [139, 145, 151, 157, 163, 169, 175, 181]

    sensor_records = []
    wafer_metrology = []
    excursion_log = []
    mfc_logged = False

    current_time = start_time
    print("Generating 200 production lots (5,000 wafers, 180,000 coupled sensor records)...")

    for lot_idx in range(1, total_lots + 1):
        lot_id = f"LOT-{lot_idx:04d}"
        assigned_tool = tools[lot_idx % len(tools)]
        tool_id = assigned_tool["tool_id"]
        chamber_id = assigned_tool["chambers"][lot_idx % 2]
        tool_type = assigned_tool["type"]

        # Chronological excursion checks
        is_rf_arc = (lot_idx == 75)
        is_throttle_stick = (lot_idx == 110)
        is_mfc_drift = (tool_id == "ETCH-02" and chamber_id == "CHB" and lot_idx in mfc_drift_lots)
        is_he_leak = (lot_idx == 185)

        if is_rf_arc:
            excursion_log.append({
                "excursion_id": "EXC-001",
                "tool_id": tool_id,
                "chamber_id": chamber_id,
                "start_lot": lot_id,
                "root_cause": "RF Match Tuning Capacitor Arc / Phase Jitter",
                "fault_category": "Plasma Generator / RF Match",
                "status": "Injected"
            })
        elif is_throttle_stick:
            excursion_log.append({
                "excursion_id": "EXC-002",
                "tool_id": tool_id,
                "chamber_id": chamber_id,
                "start_lot": lot_id,
                "root_cause": "Pendulum Throttle Valve Mechanical Servo Hunting",
                "fault_category": "Pressure Control",
                "status": "Injected"
            })
        elif is_mfc_drift and not mfc_logged:
            mfc_logged = True
            excursion_log.append({
                "excursion_id": "EXC-003",
                "tool_id": tool_id,
                "chamber_id": chamber_id,
                "start_lot": lot_id,
                "root_cause": "Progressive MFC Cl2 Calibration Drift (+0.55 to +10.5 sccm)",
                "fault_category": "Gas Delivery Drift",
                "status": "Injected"
            })
        elif is_he_leak:
            excursion_log.append({
                "excursion_id": "EXC-004",
                "tool_id": tool_id,
                "chamber_id": chamber_id,
                "start_lot": lot_id,
                "root_cause": "Electrostatic Chuck (ESC) Backside He Seal Degradation",
                "fault_category": "Wafer Thermal Clamping",
                "status": "Injected"
            })

        # Compute progressive drift profile for EXC-003 across its 8 lots (200 wafers)
        if is_mfc_drift:
            lot_rank = mfc_drift_lots.index(lot_idx)  # 0..7
            # Starts subtly at +0.55 sccm (~1.6 sigma on wafer means) then escalates
            drift_schedule = [0.55, 1.35, 2.50, 4.10, 5.80, 7.50, 9.10, 10.60]
            gas_drift_offset = drift_schedule[lot_rank]
        else:
            gas_drift_offset = 0.0

        for slot_num in range(1, wafers_per_lot + 1):
            wafer_id = f"WFR-{lot_idx:04d}-{slot_num:02d}"

            # Nominal physics baselines by tool type
            base_rf_power = 1200.0 if tool_type == "ETCH" else 950.0
            nom_pressure = 35.0 if tool_type == "ETCH" else 3.2   # mTorr vs Torr
            nom_throttle = 42.0 if tool_type == "ETCH" else 48.0   # Degrees open [5..88]
            nom_gas_flow = 150.0 if tool_type == "ETCH" else 220.0 # sccm
            nom_esc_temp = 65.0 if tool_type == "ETCH" else 400.0  # deg C
            nom_bias_v = -350.0 if tool_type == "ETCH" else -45.0  # Volts
            nom_he_flow = 12.0                                     # sccm

            # Metrology targets
            cd_mean = 28.0
            cd_sigma = 0.40
            etch_depth_mean = 180.0
            defect_count = np.random.poisson(lam=3)

            # Excursion physical impacts
            wafer_gas_offset = gas_drift_offset
            if is_mfc_drift:
                # Slight progressive ramp within each lot too
                wafer_gas_offset += (slot_num / wafers_per_lot) * 0.25
                cd_mean += wafer_gas_offset * 0.26
                defect_count += int(wafer_gas_offset * 1.5)
            if is_rf_arc:
                defect_count += np.random.poisson(lam=35)
            if is_he_leak:
                nom_he_flow += 7.5
                nom_esc_temp += 14.0
                cd_sigma = 1.4

            for step_idx in [1, 2, 3]:
                step_name = f"STEP_{step_idx}"
                duration_factor = 0.8 if step_idx == 1 else (1.2 if step_idx == 2 else 0.5)

                for t_sample in range(samples_per_step):
                    current_time += timedelta(seconds=2)

                    # 1. RF Power & Coupled DC Self-Bias (coupled physics)
                    rf_noise = np.random.normal(0.0, 8.0)
                    if is_rf_arc:
                        rf_noise += np.random.normal(0.0, 65.0)
                    rf_fwd = base_rf_power * duration_factor + rf_noise

                    # Coupling: higher forward power produces deeper negative DC bias
                    rf_delta = rf_fwd - (base_rf_power * duration_factor)
                    bias_v = nom_bias_v - 0.18 * rf_delta + np.random.normal(0.0, 3.2)

                    # Reflected power (spikes sharply on RF match capacitor arc)
                    rf_ref = np.random.exponential(scale=3.2)
                    if is_rf_arc and np.random.rand() > 0.55:
                        rf_ref += np.random.uniform(25.0, 75.0)

                    # 2. Gas Flow -> Pressure -> Throttle Valve Conductance Coupling
                    gas = nom_gas_flow + wafer_gas_offset + np.random.normal(0.0, 1.1)
                    gas_delta = gas - nom_gas_flow

                    # Throttle valve compensates slightly for gas load (or hunts if faulty)
                    if is_throttle_stick:
                        throttle_osc = np.sin(slot_num + t_sample * 0.8) * 6.5
                        throttle_ang = np.clip(nom_throttle + throttle_osc, 5.0, 88.0)
                        press_osc = -0.65 * throttle_osc if tool_type == "ETCH" else -0.08 * throttle_osc
                        press = nom_pressure + press_osc + np.random.normal(0.0, 0.35 if tool_type == "ETCH" else 0.05)
                    else:
                        # Coupled pressure change from gas delta, partially compensated by throttle
                        press_gain = 0.14 if tool_type == "ETCH" else 0.015
                        press = nom_pressure + press_gain * gas_delta + np.random.normal(0.0, 0.38 if tool_type == "ETCH" else 0.04)
                        throttle_gain = 0.25 if tool_type == "ETCH" else 1.8
                        throttle_ang = np.clip(nom_throttle + throttle_gain * (press - nom_pressure), 5.0, 88.0)

                    # 3. Thermal Coupling (RF heating vs Helium backside cooling)
                    he_flow = nom_he_flow + np.random.normal(0.0, 0.25)
                    esc_t = nom_esc_temp + 0.012 * rf_delta - 0.35 * (he_flow - 12.0) + np.random.normal(0.0, 0.30)

                    sensor_records.append((
                        current_time.strftime("%Y-%m-%d %H:%M:%S"),
                        wafer_id,
                        lot_id,
                        tool_id,
                        chamber_id,
                        step_name,
                        round(float(rf_fwd), 2),
                        round(float(rf_ref), 2),
                        round(float(press), 3),
                        round(float(throttle_ang), 2),
                        round(float(gas), 2),
                        round(float(esc_t), 2),
                        round(float(bias_v), 2),
                        round(float(he_flow), 2)
                    ))

            # Post-wafer metrology record
            measured_cd = np.random.normal(cd_mean, cd_sigma)
            measured_depth = np.random.normal(etch_depth_mean, 2.6)
            is_exc_ground_truth = 1 if (is_mfc_drift or is_rf_arc or is_throttle_stick or is_he_leak) else 0
            wafer_metrology.append((
                wafer_id,
                lot_id,
                tool_id,
                chamber_id,
                round(float(measured_cd), 3),
                round(float(measured_depth), 2),
                int(defect_count),
                is_exc_ground_truth
            ))

    print(f"Total time-series sensor records generated: {len(sensor_records):,}")
    print(f"Total wafer metrology records generated: {len(wafer_metrology):,}")

    if os.path.exists(db_path):
        os.remove(db_path)

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE tool_sensors (
        record_id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        wafer_id TEXT,
        lot_id TEXT,
        tool_id TEXT,
        chamber_id TEXT,
        recipe_step TEXT,
        rf_forward_power REAL,
        rf_reflected_power REAL,
        chamber_pressure REAL,
        throttle_valve_angle REAL,
        process_gas_flow REAL,
        esc_temperature REAL,
        bias_voltage REAL,
        backside_he_flow REAL
    )
    """)

    cur.execute("""
    CREATE TABLE wafer_metrology (
        wafer_id TEXT PRIMARY KEY,
        lot_id TEXT,
        tool_id TEXT,
        chamber_id TEXT,
        post_etch_cd_nm REAL,
        etch_depth_nm REAL,
        defect_count INTEGER,
        is_excursion INTEGER
    )
    """)

    cur.execute("""
    CREATE TABLE excursion_events (
        excursion_id TEXT PRIMARY KEY,
        tool_id TEXT,
        chamber_id TEXT,
        start_lot TEXT,
        root_cause TEXT,
        fault_category TEXT,
        status TEXT
    )
    """)

    cur.executemany("""
    INSERT INTO tool_sensors (
        timestamp, wafer_id, lot_id, tool_id, chamber_id, recipe_step,
        rf_forward_power, rf_reflected_power, chamber_pressure, throttle_valve_angle,
        process_gas_flow, esc_temperature, bias_voltage, backside_he_flow
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, sensor_records)

    cur.executemany("""
    INSERT INTO wafer_metrology (
        wafer_id, lot_id, tool_id, chamber_id, post_etch_cd_nm, etch_depth_nm, defect_count, is_excursion
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, wafer_metrology)

    for exc in excursion_log:
        cur.execute("""
        INSERT INTO excursion_events (excursion_id, tool_id, chamber_id, start_lot, root_cause, fault_category, status)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (exc["excursion_id"], exc["tool_id"], exc["chamber_id"], exc["start_lot"], exc["root_cause"], exc["fault_category"], exc["status"]))

    conn.commit()
    cur.execute("CREATE INDEX idx_tool_chamber ON tool_sensors(tool_id, chamber_id, wafer_id)")
    cur.execute("CREATE INDEX idx_wafer_met ON wafer_metrology(wafer_id)")
    conn.commit()
    conn.close()

    print(f"Dataset successfully compiled and indexed in: {db_path}")
    print(f"Database Size: {os.path.getsize(db_path) / (1024 * 1024):.2f} MB\n")


if __name__ == "__main__":
    generate_telemetry_dataset()
