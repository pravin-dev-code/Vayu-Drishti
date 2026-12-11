import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = ROOT / "datasets/insat_dataset/raw/metadata.csv"

df = pd.read_csv(CSV_PATH)

df["Category"] = df["Category"].str.upper().str.strip()
df["Set"] = df["Set"].str.lower().str.strip()

# Remove missing sequence information
df = df.dropna(subset=["Sequence", "Set", "Category"])

print("\n========== DATASET SUMMARY ==========")

print("Total Images:", len(df))
print("Unique Sequences:", df["Sequence"].nunique())

print("\n========== SPLIT-WISE SEQUENCE COUNT ==========")

for split in ["train", "validation", "test"]:

    split_df = df[df["Set"] == split]

    print(f"\n{split.upper()}")
    print("Images:", len(split_df))
    print("Unique Sequences:", split_df["Sequence"].nunique())

    print("\nCategory Distribution:")
    print(split_df["Category"].value_counts())


print("\n========== TOP 15 LARGEST SEQUENCES ==========")

sequence_counts = (
    df.groupby(["Set", "Sequence"])
    .size()
    .reset_index(name="Images")
)

print(
    sequence_counts
    .sort_values("Images", ascending=False)
    .head(15)
    .to_string(index=False)
)


print("\n========== VALIDATION SEQUENCE DISTRIBUTION ==========")

validation = df[df["Set"] == "validation"]

print(
    validation.groupby("Sequence")
    .agg(
        Images=("Category", "count"),
        Categories=("Category", "nunique")
    )
    .sort_values("Images", ascending=False)
    .to_string()
)


print("\n========== TEST SEQUENCE DISTRIBUTION ==========")

test = df[df["Set"] == "test"]

print(
    test.groupby("Sequence")
    .agg(
        Images=("Category", "count"),
        Categories=("Category", "nunique")
    )
    .sort_values("Images", ascending=False)
    .to_string()
)

print("\nSequence Analysis Completed!")