import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 1. Load raw files again
sensors = pd.read_csv(os.path.join(BASE_DIR, "data", "secom", "secom.data"), header=None, sep=r"\s+", na_values="NaN")
labels = pd.read_csv(os.path.join(BASE_DIR, "data", "secom", "secom_labels.data"), header=None, sep=r"\s+")

print("Starting number of sensors:", sensors.shape[1])

# 2. Rule 1: Keep only sensors that have at least 60% real numbers (drop >40% blank sensors)
# axis=1 means drop columns (0 = rows, 1 = columns)
min_valid_rows = int(0.60 * len(sensors))
sensors_step1 = sensors.dropna(axis=1, thresh=min_valid_rows)
print("After dropping mostly-empty sensors (>40% blank):", sensors_step1.shape[1])

# 3. Rule 2: Fill remaining small blank gaps using each sensor's Median (middle value)
# Note: Global median fill is used here for EDA exploration; script 04 computes fold-local medians
# strictly inside each Cross-Validation training fold to guarantee zero test-set leakage.
sensors_filled = sensors_step1.fillna(sensors_step1.median())

# 4. Rule 3: Drop "frozen clock" sensors whose standard deviation (wobble) is zero
wobble = sensors_filled.std()
sensors_clean = sensors_filled.loc[:, wobble > 0]
print("After dropping frozen zero-wobble sensors:", sensors_clean.shape[1])

# 5. Confirm zero blank cells remain!
print("Remaining blank (NaN) cells:", sensors_clean.isna().sum().sum())

# 6. Give clean column names to labels and save clean CSV ("Comma-Separated Values") files
labels.columns = ["Quality", "Timestamp"]
sensors_clean.to_csv(os.path.join(BASE_DIR, "data", "secom", "clean_sensors.csv"), index=False)
labels.to_csv(os.path.join(BASE_DIR, "data", "secom", "clean_labels.csv"), index=False)
print("\nSaved clean_sensors.csv and clean_labels.csv successfully!")
