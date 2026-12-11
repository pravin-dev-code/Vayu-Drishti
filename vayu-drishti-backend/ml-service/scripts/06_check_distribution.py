import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = ROOT / "datasets/insat_dataset/raw/metadata.csv"

df = pd.read_csv(CSV_PATH)

df["Set"] = df["Set"].astype(str).str.strip().str.lower()
df["Category"] = df["Category"].astype(str).str.strip().str.upper()

print("\nFULL DATASET DISTRIBUTION")
print(pd.crosstab(df["Category"], df["Set"]))

# Check first 2000 training records
train_df = df[df["Set"] == "train"]

print("\nFIRST 2000 TRAINING IMAGES")
print(train_df.head(2000)["Category"].value_counts())

# Check complete training distribution
print("\nCOMPLETE TRAINING DISTRIBUTION")
print(train_df["Category"].value_counts())