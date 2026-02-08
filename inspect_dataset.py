import pandas as pd

# -----------------------------
# 1. Load Dataset
# -----------------------------
file_path = "data/windows10_dataset.csv"
df = pd.read_csv(file_path)

print("=" * 50)
print("DATASET BASIC INFORMATION")
print("=" * 50)

print("\nShape:", df.shape)

print("\nColumns:")
for col in df.columns:
    print(col)

print("\nFirst 5 rows:")
print(df.head())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

# -----------------------------
# 2. Label Analysis
# -----------------------------
print("\n" + "=" * 50)
print("LABEL ANALYSIS")
print("=" * 50)

# Check 'label' column
if "label" in df.columns:
    print("\n'label' column found.")
    print("Unique values:", df["label"].unique())
    print("Distribution:\n", df["label"].value_counts())

# Check 'type' column
if "type" in df.columns:
    print("\n'type' column found.")
    print("Unique values:", df["type"].unique())
    print("Distribution:\n", df["type"].value_counts())

# -----------------------------
# 3. Imbalance Check
# -----------------------------
if "label" in df.columns:
    class_counts = df["label"].value_counts()
    print("\nClass Balance Ratio:")
    print(class_counts / len(df))

# -----------------------------
# 4. Leakage Warning
# -----------------------------
if "type" in df.columns and "label" in df.columns:
    print("\n⚠ WARNING:")
    print("The 'type' column contains attack names.")
    print("Do NOT use 'type' as a feature during training.")
    print("Drop it to avoid data leakage.")

print("\n" + "=" * 50)
print("END OF INSPECTION")
print("=" * 50)
