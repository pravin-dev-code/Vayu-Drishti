import pandas as pd

df = pd.read_csv("datasets/insat_dataset/raw/metadata.csv")

# Check unique dataset splits for each sequence
sequence_split = df.groupby("Sequence")["Set"].nunique()

# Find sequences appearing in multiple sets
leaked_sequences = sequence_split[sequence_split > 1]

print("Total Sequences:", df["Sequence"].nunique())

print("Leaked Sequences:", len(leaked_sequences))

if len(leaked_sequences) > 0:

    print("\nSEQUENCE DATA LEAKAGE FOUND!")

    print(
        df[df["Sequence"].isin(leaked_sequences.index)]
        [["Sequence", "Name", "Set"]]
        .drop_duplicates()
        .sort_values("Sequence")
    )

else:

    print("\nNO SEQUENCE DATA LEAKAGE FOUND!")