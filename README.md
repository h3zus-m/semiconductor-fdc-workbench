# Semiconductor Fab Excursion Detection & Fault Detection and Classification (FDC) Yield Workbench

**Author:** Harsh Nileshkumar Mistry  
**Timeline:** May 2026 - June 2026  
**Portfolio:** [h3zus-m.github.io](https://h3zus-m.github.io/) | **GitHub:** [github.com/h3zus-m](https://github.com/h3zus-m) | **LinkedIn:** [linkedin.com/in/harshmistry8111](https://www.linkedin.com/in/harshmistry8111/) | **Email:** harshnil@usc.edu

---

## Executive Summary: Why Factories Need Both Physics-Based SPC and Machine Learning FDC

When manufacturing microchips on **300 mm silicon wafers**, dozens of chambers expose each wafer to plasma gases, radio-frequency (**RF**) power, vacuum pressure, and heat. If a component such as a **Mass Flow Controller (MFC)** drifts subtly by just a single fraction of a standard deviation (`1-sigma`), wafers can silently lose critical line width (**Critical Dimension, CD**) or accumulate defects for hours before end-of-line inspection catches the damage.

This workbench builds and stress-tests an end-to-end **Statistical Process Control (SPC)** and **Fault Detection and Classification (FDC)** engineering pipeline across **two complementary environments**:

1. **Real Factory Benchmark (`UCI SECOM` Semiconductor Dataset, 1,567 Wafers, 590 Sensors):** Demonstrates why textbook single-sensor Shewhart `3-sigma` charts catch only **1.0%** of all failures (**`0.0%` on unseen future failures `#1078+`**), why naive `436`-sensor **Principal Component Analysis (PCA)** triggers **27.0% future false alarms** under multi-month equipment aging and `30,665-sigma` sensor glitches (`Q = 1.44 billion`), and how a **leakage-free 5-fold Cross-Validated Top-30 `RobustScaler` Random Forest** achieves **`0.734` blind `ROC-AUC`** (plus **`0.645` strict chronological future holdout `ROC-AUC`** quantifying real-world multi-month concept drift).
2. **Physics-Coupled Fab Telemetry Simulator & SQLite Yield Engine (`180,000` Records, `5,000` Wafers):** Simulates a multi-toolset fab (`ETCH-01`, `ETCH-02`, `PECVD-01`) in a **`30.62 MB` indexed `SQLite` database** (`simulator/fab_telemetry.db`) catching **all 4 plant-wide hardware excursions** with automated sensor root-cause isolation (`EXC-001`..`EXC-004`). Shows how **Exponentially Weighted Moving Average (`EWMA`)** and **Cumulative Sum (`CUSUM`)** catch progressive `Cl2` gas drift in **6 to 7 wafers** (`8.4` minutes chamber runtime / `0.7` hours operational dispatch) versus **13 wafers** (`3-sigma` Shewhart) or **18.5 hours** (lagging inline metrology), protecting **192 / 200 wafers** (**`$441,600.00`** net scrap avoided on a **`$460,000.00`** exposure model).

---

## First-Principles Intuition ("Level 0" Guide to Every Metric in This Repo)

Every equation in this repository maps to simple, physical factory intuition:

* **Why Shewhart `3-sigma` misses subtle drifts (Cruise Control Analogy):** A **Shewhart Control Chart** checks one wafer at a time against a wide `±3-sigma` safety fence (**Upper Control Limit, UCL**, and **Lower Control Limit, LCL**, covering `99.7%` of normal random variation around the **Centerline, CL**). If a car drifts slowly from `60 mph` to `63 mph` while hitting normal bumps of `±5 mph`, no single instant looks weird, so the wide alarm stays silent.
* **Why `EWMA` and `CUSUM` catch micro-drifts fast (Weighted Memory vs. Piggybank):**
  * **Exponentially Weighted Moving Average (`EWMA`, `lambda = 0.2`):** Blends `20%` of the newest wafer with `80%` of recent history, smoothing away random wafer-to-wafer bounce so a small `+0.35 sccm` (`1-sigma`) creep crosses tightened control limits (`~150.37 sccm`) rapidly.
  * **Tabular Cumulative Sum (`CUSUM`, `k = 0.5-sigma`, `h = 5.0-sigma`):** Acts like a piggybank that saves any excess nudge beyond `0.5` standard deviations and sounds the alarm the moment accumulated drift hits `5.0` standard deviations.
  * **Critical Production Detail (`PM` Reset):** Because `EWMA` and `CUSUM` remember prior wafers, failing to reset their state after **Preventive Maintenance (`PM`)** hardware repair leaves residual memory that causes post-fix false alarms (`2.15%` raw `FPR` vs **`0.00%` `FPR`** with automated `PM` reset).
* **Multivariate `PCA`, Hotelling's `T^2`, and Jackson-Mudholkar `Q-Residuals` (`SPE`):**
  * Instead of watching hundreds of dials individually, **Principal Component Analysis (`PCA`)** discovers the main coordinated operating patterns (for example, `RF` forward power rising together with `DC` self-bias voltage).
  * **Hotelling's `T^2` (In-Model Distance):** Checks whether a wafer is operating unusually *far* along known normal patterns (like pushing a car smoothly to `130 mph`). Calibrated using the exact `99%` `F`-distribution limit.
  * **Jackson-Mudholkar `Q-Residuals` / Squared Prediction Error (`SPE`):** Checks whether a wafer *broke the physical relationship* between sensors (like pressing the gas pedal while speed drops). Any unmodeled mismatch between real sensors and the `PCA` reconstruction drives up `Q`, evaluated against the exact **Jackson-Mudholkar (1979)** `99%` threshold.
* **How to Read All Charts at a Glance:**
  * **Process Objective vs. Quality Labels:** Our system catches **abnormal chamber behavior during wafer processing** so engineers lock broken tools early (preventing `$441,600.00` scrap), using end-of-line **Pass (`Green`) / Fail (`Red`)** labels strictly as a blind grading answer key.
  * **Safe Box (`T^2` Blue Vertical Line & `Q` Orange Horizontal Line):** Inside the bottom-left corner = normal machine behavior; anywhere right of the Blue line or above the Orange line triggers an alarm.
  * **`ROC` Curve (`Sensitivity Knob`):** Moving **LEFT** reduces false alarms (`FPR`); moving **UP** catches more broken wafers (`Recall / TPR`). The dashed gray diagonal (`0.500`) equals blind coin flipping.

---

## Track 1: Real Semiconductor Factory Benchmark (`UCI SECOM`)

Data source: [UCI Machine Learning Repository SECOM Dataset](https://archive.ics.uci.edu/dataset/179/secom) (`1,567` production wafers collected `Jul 19, 2008` to `Oct 17, 2008`, `590` sensor channels, `104` Yield Fails = `6.6%` failure rate).

### Pipeline Architecture (`01` -> `04`)

| Script | Responsibility | Verified Input -> Output |
| :--- | :--- | :--- |
| [`01_inspect_data.py`](01_inspect_data.py) | Audits raw fixed-space sensor logs (`secom.data`, `secom_labels.data`) | `1,567` wafers (`1,463` Pass / `104` Fail), `590` sensors, `41,951` `NaN` cells |
| [`02_clean_data.py`](02_clean_data.py) | Drops `>40%` missing sensors, imputes medians, drops `0`-variance frozen channels | `590 -> 558 -> 442` active sensors (`0` `NaN` values) into clean `CSV` files |
| [`03_spc_and_pca_fdc.py`](03_spc_and_pca_fdc.py) | Benchmarks Shewhart `3-sigma`, `EWMA`, and `20`-PC Multivariate `PCA` (`T^2` & `Q`) | Diagnoses why `20`-PC `PCA` hits `27.0%` future `FPR` & `Q_max = 1.44e9` |
| [`04_smart_fdc_classifier.py`](04_smart_fdc_classifier.py) | Leak-free `5`-fold `CV` + chronological future holdout, fold-local cleaning, `RobustScaler` (`±6 IQR`), `RandomForestClassifier` | **`0.734` `5`-Fold `AUC`** / **`0.645` Future Holdout `AUC`** (`5.4% - 13.1%` `FPR`) |

### Key Verified Discoveries on `SECOM`

* **Univariate `SPC` (`Column '59'`, #1 Culprit Sensor shifting `0.64-sigma` on Fail):**
  * **Shewhart `3-Sigma` (`CL = 4.01`, `UCL = 36.03`, `LCL = -28.00`):** `0.0%` Future Pass `FPR` (`0 / 463`), **`1.0%` All-Fail Recall** (`1 / 104`), and **`0.0%` Strict Future Fail Recall** (`0 / 26` after wafer `#1077`).
  * **`EWMA` (`lambda = 0.2`, `L = 3.0`):** `0.0%` Future Pass `FPR` (`0 / 463`), **`10.6%` All-Fail Recall** (`11 / 104`, **11x higher overall catch** vs Shewhart during the early regime before wafer `#450`), and `0.0%` after `Col '59'` shifts downward (`#1078+`).
* **Why Naive `436`-Sensor `PCA` Fails on Real Aging Fab Tools:**
  * Fitted strictly on the first `1,000` healthy passing wafers (`indices 0..1077`), `20` Principal Components explain `41.0%` of baseline variance (`Hotelling's T^2 99% Limit = 38.72`, `Jackson-Mudholkar Q Limit = 347.11`).
  * Within-period Pass (`#0..1077`) `FPR` is `13.0%` (`130 / 1000`), jumping to **`27.0%` `FPR`** (`125 / 463`) on unseen future healthy wafers (`#1078+`) due to multi-month tool drift, while catching `34.6%` (`9 / 26`) of future fails and `29.8%` (`31 / 104`) overall fails.
  * **Glitch Audit:** Unseen healthy `Wafer #1320` exhibits a telemetry glitch in `Column '140' = 9998.89` (**`30,665` standard deviations** above baseline), exploding `Q_max` to **`1,442,529,641` (`~1.44e9`)** and compressing normal clusters on raw log charts.
  * **Ablation Proof:** Even after clipping outliers to `±6-sigma` (`Q_max` drops to `932.8`), feeding all `436` unscreened sensors into static `PCA` still triggers **`37.8%` `FPR`** (`175 / 463`) and `36.5%` Recall (`38 / 104`) because multi-month equipment aging across irrelevant sensors swamps the `0.64-sigma` failure signal.
* **Supervised Robust `FDC` Classifier (`04_smart_fdc_classifier.py`):**
  * Using fold-isolated missingness filtering, median fill, zero-variance pruning, Top-`30` `t-score` screening, **Interquartile Range (`IQR`) `RobustScaler`** clipped to `±6`, and a balanced `300`-tree `Random Forest` (`5`-fold `StratifiedKFold`):
    * **5-Fold Blind `ROC-AUC`:** **`0.734`** (vs `0.500` random baseline).
    * **Strict Chronological Future Holdout (`#1078+`) `ROC-AUC`:** **`0.645`** (explicitly quantifying concept drift between Jul-Sep training and Oct production, motivating periodic model retraining in fab deployments).
    * **Threshold `>= 0.40`:** `13.1%` False Positive Rate (`FPR`), `42.3%` Recall (`Alarm Zone: 44 Red + 192 Green | Safe Zone: 1,271 Green + 60 Red`).
    * **Threshold `>= 0.45`:** `8.5%` `FPR`, `27.9%` Recall (`Alarm Zone: 29 Red + 124 Green | Safe Zone: 1,339 Green + 75 Red`).
    * **Threshold `>= 0.50`:** `5.4%` `FPR`, `20.2%` Recall (`Alarm Zone: 21 Red + 79 Green | Safe Zone: 1,384 Green + 83 Red`).
    * **Top Predictive Sensors:** `Col '59'` (`0.1276`), `Col '103'` (`0.0765`), `Col '33'` (`0.0487`), `Col '510'` (`0.0439`), `Col '21'` (`0.0435`).
    * **Why Do `60 - 83` Red Failures Still Sit Inside the Safe Zone?** Three physical factory realities: (1) **`14:1` Class Imbalance** (`1,463` Pass vs `104` Fail = `93.4%` vs `6.6%`), (2) **Unobserved Downstream Steps** (defects occurring after logged upstream tools show normal upstream dials), and (3) **Subtle Signal Overlap** (`0.64-sigma` max shift). With zero test leakage or synthetic oversampling, `0.734 ROC-AUC` aligns directly with published `SECOM` baselines (`22.5% - 28.4% FPR` for `57% - 60%` Recall in `secom.names`) while cutting false alarms **3x to 5x** vs naive `PCA`.

#### Visual Proof: Real `SECOM` Factory Pipeline

1. **Univariate `SPC` (`Shewhart` vs. `EWMA` on `Column '59'`):**
   ![Real SECOM SPC Top Sensor](plots/secom_spc_top_sensor.png)

2. **Multivariate `PCA` Diagnosis (`10^9` Telemetry Glitch vs. Zoomed Multi-Month Drift Cloud):**
   ![Real SECOM PCA T2 vs Q](plots/secom_pca_t2_vs_q.png)

3. **Leak-Free `Top-30 Robust Random Forest` (`ROC` Curve & Feature Importance):**
   ![Real SECOM Smart FDC Results](plots/secom_smart_fdc_results.png)

4. **Side-by-Side Wafer Separation (`BEFORE`: Basic `PCA` at `27.0%` `FPR` vs. `AFTER`: Upgraded Random Forest at `5.4% - 8.5%` `FPR`):**
   ![Real SECOM Before vs After Wafer Separation](plots/secom_smart_fdc_wafer_separation.png)

---

## Track 2: Physics-Coupled Fab Telemetry Simulator & SQLite FDC Engine (`simulator/`)

Because public datasets like `SECOM` anonymize sensor names and chamber states, [`simulator/`](simulator/) models a full physics-coupled **300 mm plasma etch & Plasma-Enhanced Chemical Vapor Deposition (`PECVD`)** fab inside a relational **`SQLite`** database ([`simulator/fab_telemetry.db`](simulator/fab_telemetry.db), `30.62 MB`).

### Simulated Fab Architecture & Physical Coupling (`simulator/generate_fab_telemetry.py`)

* **Scale:** `200` production lots (`5,000` wafers, `25` wafers/lot) across `3` dual-chamber tools (`ETCH-01`, `ETCH-02`, `PECVD-01`, chambers `CHA` / `CHB`), recording `3` recipe steps x `12` time-series samples (`2`-second sample interval) = **`180,000` sensor rows** + **`5,000` metrology rows**.
* **Coupled Physics Modeled:**
  * **Gas-Pressure-Throttle Conductance:** Chamber pressure (`mTorr` on Etch, `Torr` on `PECVD`) scales dynamically with process gas flow (`sccm` = standard cubic centimeters per minute) and throttle valve opening bounded physically within `[5°, 88°]`.
  * **Radio-Frequency (`RF`) & Self-Bias Coupling:** Direct-Current (`DC`) wafer bias voltage (`V`) scales proportionally with `RF` forward power (`W` = Watts).
  * **Thermal Equilibrium:** **Electrostatic Chuck (`ESC`)** wafer temperature (`deg C`) balances `RF` plasma heating against backside Helium (`He`) cooling flow (`sccm`).
* **Four Chronological Excursions Injected:**
  1. `EXC-001` (`LOT-0075`, `ETCH-01 CHB`): `RF` match capacitor arc (`RF` reflected power spikes & `DC` bias instability).
  2. `EXC-002` (`LOT-0110`, `PECVD-01 CHA`): Pendulum throttle valve mechanical servo hunting (coupled pressure & throttle oscillation).
  3. `EXC-003` (`LOT-0139` to `LOT-0181`, `ETCH-02 CHB`, `8` chamber lots = **`200` exposed wafers**): Progressive `Cl2` **Mass Flow Controller (`MFC`)** calibration drift starting subtly at `+0.55 sccm` (`~1.6-sigma`) and ramping to `+10.60 sccm`, degrading `post_etch_cd_nm` (`nm` = nanometers) and defect counts.
  4. `EXC-004` (`LOT-0185`, `PECVD-01 CHB`): `ESC` backside Helium seal degradation (`He` leak & thermal runaway).

### Verified Detection Speed & Classification Benchmark (`ETCH-02 CHB`, `850` Wafers)

| Detector Algorithm | `EXC-003` First Trigger Delay | `TP` / `FP` / `FN` | Precision | Recall | `F1` | Overall `FPR` (`Pre-EXC`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Tabular `CUSUM` (`w/ PM Reset`)** | **6 wafers** (`WFR-0139-07`) | `194 / 0 / 6` | `100.0%` | `97.0%` | `98.5%` | `0.00%` (`0.00%`) |
| **`EWMA` (`w/ PM Reset, lam=0.2, L=3.3`)** | **7 wafers** (`WFR-0139-08`) | `189 / 0 / 11` | `100.0%` | `94.5%` | `97.2%` | `0.00%` (`0.00%`) |
| **`EWMA` Raw (No `PM` Reset)** | `7 wafers` (`WFR-0139-08`) | `189 / 14 / 11` | `93.1%` | `94.5%` | `93.8%` | `2.15%` (`0.00%`) |
| **Nelson All 8 Run Rules** | `7 wafers` (`WFR-0139-08`) | `189 / 15 / 11` | `92.6%` | `94.5%` | `93.6%` | `2.31%` (`2.09%`) |
| **Shewhart Rule 1 (`>3-sigma`)** | `13 wafers` (`WFR-0139-14`) | `178 / 1 / 22` | `99.4%` | `89.0%` | `93.9%` | `0.15%` (`0.17%`) |
| **Multivariate `PCA` (`4` PCs, `T^2` or `JM-Q`)** | `15 wafers` (`WFR-0139-16`) | `174 / 15 / 26` | `92.1%` | `87.0%` | `89.5%` | `2.31%` (`2.26%`) |

Baseline parameters (`CL = 150.01 sccm`, `3-sigma UCL/LCL = 150.98 / 149.04 sccm`, Subgroup `n=5` `X-bar UCL/LCL = 150.44 / 149.58 sccm`, `R-bar = 0.75 sccm`, `R-UCL = 1.58 sccm`, `PCA` Variance Retained = `68.5%`, `T^2` Limit = `13.81`, `Jackson-Mudholkar Q` Limit = `9.94`).

### Plant-Wide Multivariate `FDC` Excursion Audit & Auto-Isolation (`EXC-001` .. `EXC-004`)

Using the same 9-sensor `PCA` (`4` Principal Components, `99%` limits) across all monitored tools in `fab_telemetry.db`, the engine automatically detects and isolates all four injected hardware failures:

| Excursion ID | Tool & Chamber | Hardware Root Cause | Recall (Caught) | `FPR` | Auto-Isolated Culprit Sensors (`avg z`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `EXC-001` | `ETCH-01 CHB` | `RF` Match Capacitor Arc | **`100.0%` (`25/25`)** | `2.62%` | `rf_ref_max (15.2s)`, `rf_fwd_mean (6.6s)` |
| `EXC-002` | `PECVD-01 CHA` | Throttle Valve Servo Hunting | **`100.0%` (`25/25`)** | `2.67%` | `throttle_mean (42.2s)`, `press_range (29.7s)` |
| `EXC-003` | `ETCH-02 CHB` | Progressive `Cl2` `MFC` Drift | `87.0%` (`174/200` `PCA`; **`97.0%` `CUSUM`**) | `2.31%` (`0.00%`) | `gas_mean (16.2s)`, `throttle_mean (6.3s)` |
| `EXC-004` | `PECVD-01 CHB` | `ESC` Backside `He` Seal Leak | **`100.0%` (`25/25`)** | `1.75%` | `esc_temp_mean (127.6s)`, `he_flow_mean (109.2s)` |

### Excursion Containment & Scrap Mitigation Model (`simulator/containment_analysis.py`)

* **Automated Out-of-Control Action Plan (`OCAP`) Interlock:** First combined `FDC` trigger (`WFR-0139-08`, `Wafer #8`, **`8.4` minutes** of continuous chamber runtime / **`0.7` hours** operational shift dispatch vs **`18.5` hours** lagging inline metrology) locks the chamber and protects **`192 / 200` wafers**.
* **Direct Chamber Triage & Containment (`Phases 1-5`):** Drops from **`38.0 hrs` -> `11.2 hrs`** (**`-70.5%`**, saving `26.8 hrs`), driven by `96.2%` faster anomaly detection (`18.5h -> 0.7h`), instant automated tool hold (`1.0h -> 0.0h`), and automated trace fault isolation (`9.0h -> 4.0h`).
* **End-to-End Fab Containment Cycle:** Including a fixed `140.0h` (`~5.8`-day) **Service-Level Agreement (`SLA`)** for downstream **Work-in-Process (`WIP`)** inline metrology and **Material Review Board (`MRB`)** disposition queues across exposed lots, full-cycle containment drops from **`178.0 hrs` -> `151.2 hrs`** (**`-15.1%` cycle reduction**).
* **Modeled Silicon Scrap Avoidance (`$2,300.00` per `300 mm` wafer):** Reduces gross scrap exposure from **`$460,000.00`** (`200` wafers) down to **`$18,400.00`** (`8` wafers) = **`$441,600.00` net scrap avoided**.

#### Visual Proof: Physics-Coupled Fab Simulator

1. **First-Principles `1-sigma` (`+0.35 sccm`) Micro-Drift Proof (`EWMA` catches in `13` wafers vs. `52` for Shewhart, 4x faster):**
   ![EWMA vs Shewhart Micro-Drift](simulator/plots/ewma_microdrift_comparison.png)

2. **3-Panel `SPC` Monitoring on `ETCH-02 / CHB` (`Individuals + Nelson 8-Rules`, `Subgroup R-Chart`, `EWMA`):**
   ![Simulator SPC Control Charts](simulator/plots/spc_control_charts.png)

3. **Multivariate `PCA` Fault Isolation (`Hotelling's T^2` vs. `Jackson-Mudholkar Q` on `EXC-003`):**
   ![Simulator Multivariate PCA](simulator/plots/multivariate_anomaly_detection.png)

4. **Plant-Wide Multi-Tool `FDC` Audit & Hardware Root-Cause Attribution (`EXC-001` .. `EXC-004`):**
   ![Simulator Plant-Wide Fault Isolation](simulator/plots/plant_wide_fault_isolation.png)

5. **Containment Lifecycle & `$441,600` Scrap Mitigation:**
   ![Simulator Containment and Scrap Reduction](simulator/plots/containment_scrap_reduction.png)

---

## Repository Structure

```text
semiconductor-fdc-workbench/
├── 01_inspect_data.py                          # Real SECOM dataset shape, label distribution, and NaN audit
├── 02_clean_data.py                            # Sensor missingness filter (>40%), median fill, zero-wobble removal
├── 03_spc_and_pca_fdc.py                       # SECOM Shewhart/EWMA vs. 436-sensor PCA & glitch diagnostics
├── 04_smart_fdc_classifier.py                  # Leak-free 5-fold CV Top-30 RobustScaler Random Forest
├── requirements.txt                            # Pinned minimum Python dependencies
├── README.md                                   # Project documentation & first-principles engineering guide
├── data/
│   └── secom/                                  # UCI SECOM raw files (secom.data, secom_labels.data) & clean CSVs
├── plots/                                      # Generated Real SECOM benchmark figures
│   ├── secom_spc_top_sensor.png
│   ├── secom_pca_t2_vs_q.png
│   ├── secom_smart_fdc_results.png
│   └── secom_smart_fdc_wafer_separation.png
├── simulator/                                  # Physics-coupled multi-chamber fab telemetry & SQLite FDC suite
│   ├── generate_fab_telemetry.py               # Generates 180,000 coupled sensor records & 4 excursions into SQLite
│   ├── spc_anomaly_engine.py                   # Parameterized SQLite queries, 8 Nelson rules, Xbar/R, EWMA, CUSUM, PCA
│   ├── containment_analysis.py                 # Database-driven OCAP wafer protection & $460K scrap mitigation model
│   ├── visualize_workbench.py                  # Exports simulator SPC, PCA, plant-wide attribution & containment charts
│   ├── run_project_1.py                        # End-to-end simulator runner (completes in ~10 seconds)
│   ├── ewma_vs_shewhart_microdrift_demo.py     # Standalone 1-sigma micro-drift visual benchmark
│   ├── fab_telemetry.db                        # Pre-built 30.62 MB indexed SQLite fab telemetry database
│   └── plots/                                  # Generated simulator figures
│       ├── ewma_microdrift_comparison.png
│       ├── spc_control_charts.png
│       ├── multivariate_anomaly_detection.png
│       ├── plant_wide_fault_isolation.png
│       └── containment_scrap_reduction.png
└── tests/
    └── test_fdc_workbench.py                   # Unit & integration suite (Nelson rules, PM reset, PCA, DB & SECOM)
```

---

## Quickstart & Reproducibility

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Track 1: Real Semiconductor Factory (`SECOM`) Pipeline

```bash
python 01_inspect_data.py
python 02_clean_data.py
python 03_spc_and_pca_fdc.py
python 04_smart_fdc_classifier.py
```

### 3. Run Track 2: Physics-Coupled Fab Simulator & SQLite FDC Workbench

```bash
python simulator/run_project_1.py
python simulator/ewma_vs_shewhart_microdrift_demo.py
```

### 4. Run Automated Verification Test Suite

```bash
python -m unittest discover -s tests -v
```
