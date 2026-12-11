import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = ROOT / "datasets/insat_dataset/raw/metadata.csv"

df = pd.read_csv(CSV_PATH)

# Clean category names
df["Category"] = df["Category"].str.upper().str.strip()

# Convert wind speed to numeric
df["MSWS kts"] = pd.to_numeric(df["MSWS kts"], errors="coerce")

# Remove missing values
df = df.dropna(subset=["Category", "MSWS kts"])

print("\nCATEGORY-WISE WIND SPEED ANALYSIS")

result = df.groupby("Category")["MSWS kts"].agg(
    Count="count",
    Minimum="min",
    Maximum="max",
    Average="mean",
    Median="median"
)

print(result.round(2))

print("\nVALIDATION DATA ANALYSIS")

validation = df[df["Set"].str.lower() == "validation"]

print(
    validation.groupby("Category")["MSWS kts"]
    .agg(["count", "min", "max", "mean"])
    .round(2)
)