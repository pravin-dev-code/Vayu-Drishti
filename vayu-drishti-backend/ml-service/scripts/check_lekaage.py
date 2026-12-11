import pandas as pd
import re

# Load CSV
df = pd.read_csv("datasets/insat_dataset/raw/metadata.csv")

# Extract original filename
def get_original_name(filename):

    filename = re.sub(
        r'_(flip_h|flip_v|rot_90|rot_180|rot_270)$',
        '',
        filename.rsplit('.', 1)[0]
    )

    return filename

df["original"] = df["filename"].apply(get_original_name)

# Check whether original images exist in multiple sets
leakage = df.groupby("original")["Set"].nunique()

leaked_images = leakage[leakage > 1]

print("Total original images:", df["original"].nunique())

print("Leaked original images:", len(leaked_images))

if len(leaked_images) > 0:
    print("\nDATA LEAKAGE FOUND!")

    print(df[df["original"].isin(leaked_images.index)][
        ["filename", "original", "Set"]
    ].head(20))

else:
    print("\nNo augmentation leakage found!")