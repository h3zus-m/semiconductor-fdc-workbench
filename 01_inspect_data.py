import os
import pandas as pd  # pandas = Python's super-powered Excel spreadsheet tool

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 1. Open both raw text files from the data/ folder
# header=None means the file has no column titles at the top
# sep=r"\s+" means columns are separated by spaces (not commas)
# na_values="NaN" means "NaN" ("Not a Number") = a blank/missing sensor reading
sensors = pd.read_csv(os.path.join(BASE_DIR, "data", "secom", "secom.data"), header=None, sep=r"\s+", na_values="NaN")
labels = pd.read_csv(os.path.join(BASE_DIR, "data", "secom", "secom_labels.data"), header=None, sep=r"\s+")

# 2. Print the size of our factory dataset (Rows = wafers, Columns = sensors)
print("Sensors table shape (Rows, Columns):", sensors.shape)
print("Labels table shape (Rows, Columns):", labels.shape)

# 3. Count how many wafers Passed (-1) vs Failed (1)
print("\nWafer Quality Count (-1 = Pass, 1 = Fail):")
print(labels[0].value_counts())

# 4. Count how many missing (NaN) sensor cells exist in total
total_missing = sensors.isna().sum().sum()
print("\nTotal blank/missing sensor readings (NaN):", total_missing)

# 5. Peek at the first 5 rows and first 6 sensors
print("\nFirst 5 wafers (first 6 sensors):")
print(sensors.iloc[:5, :6])
