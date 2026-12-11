import os
import pandas as pd
from PIL import Image
from collections import Counter
from pathlib import Path
from tqdm import tqdm

# =====================================
# 1. DATASET PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

CSV_PATH = BASE_DIR / "datasets" / "insat_dataset" / "raw" / "metadata.csv"

IMAGE_DIR = BASE_DIR / "datasets" / "insat_dataset" / "raw" / "Cropped_cyclone_images"

# =====================================
# 2. LOAD CSV
# =====================================

print("\n========== LOADING DATASET ==========\n")

df = pd.read_csv(CSV_PATH)

df.columns = df.columns.str.strip()

# Remove unnecessary index column
df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

print("Total CSV Records:", len(df))

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 Records:")
print(df.head())

# =====================================
# 3. MISSING VALUES
# =====================================

print("\n========== MISSING VALUES ==========\n")

print(df.isnull().sum())

# =====================================
# 4. CYCLONE INFORMATION
# =====================================

print("\n========== CYCLONE INFORMATION ==========\n")

print("Cyclone Distribution:")
print(df["Name"].value_counts())

print("\nCategory Distribution:")
print(df["Category"].value_counts())

print("\nWind Speed Statistics:")
print(df["MSWS kts"].describe())

# =====================================
# 5. DATASET SPLIT
# =====================================

print("\n========== DATASET SPLIT ==========\n")

print(df["Set"].value_counts(dropna=False))

# =====================================
# 6. SEQUENCE INFORMATION
# =====================================

print("\n========== SEQUENCE INFORMATION ==========\n")

print("Unique Sequences:", df["Sequence"].nunique())

print("Total Records:", len(df))

# =====================================
# 7. IMAGE COUNT
# =====================================

print("\n========== IMAGE INSPECTION ==========\n")

image_paths = []

for root, dirs, files in os.walk(IMAGE_DIR):

    for file in files:

        if file.lower().endswith((".jpg", ".jpeg", ".png")):

            image_paths.append(Path(root) / file)

print("Total Images:", len(image_paths))

# =====================================
# 8. IMAGE DIMENSIONS
# =====================================

dimensions = Counter()

corrupted_images = []

print("\nChecking image dimensions and corruption...")

for path in tqdm(image_paths):

    try:

        with Image.open(path) as img:

            img.verify()

        with Image.open(path) as img:

            dimensions[img.size] += 1

    except Exception:

        corrupted_images.append(str(path))

print("\nImage Dimensions:")

for size, count in dimensions.most_common():

    print(size, ":", count)

print("\nCorrupted Images:", len(corrupted_images))

# =====================================
# 9. IMAGE AND CSV MATCHING
# =====================================

print("\n========== IMAGE MATCHING ==========\n")

image_names = {
    path.name.casefold()
    for path in image_paths
}

csv_names = set(
    df["filename"].dropna().astype(str).str.strip().str.casefold()
)

matched = csv_names.intersection(image_names)

missing = csv_names - image_names

print("CSV Unique Filenames:", len(csv_names))

print("Matched Filenames:", len(matched))

print("Missing Filenames:", len(missing))

if missing:

    print("\nFirst 20 Missing Files:")

    print(list(missing)[:20])

# =====================================
# 10. AUGMENTED IMAGE INFORMATION
# =====================================

print("\n========== AUGMENTATION INFORMATION ==========\n")

augmented = [
    path.name for path in image_paths
    if any(tag in path.stem.lower() for tag in
           ["_flip_h", "_flip_v", "_rot_90",
            "_rot_180", "_rot_270"])
]

print("Augmented Images:", len(augmented))

print("Other Images:", len(image_paths) - len(augmented))

# =====================================
# 11. DUPLICATE CSV RECORDS
# =====================================

print("\n========== DUPLICATE INFORMATION ==========\n")

print("Duplicate CSV Rows:", df.duplicated().sum())

print(
    "Duplicate Filename References:",
    df["filename"].duplicated().sum()
)

# =====================================
# 12. FINAL SUMMARY
# =====================================

print("\n========== FINAL SUMMARY ==========\n")

print("CSV Records:", len(df))

print("Total Images:", len(image_paths))

print("Corrupted Images:", len(corrupted_images))

print("Matched Filenames:", len(matched))

print("Missing Filenames:", len(missing))

print("Augmented Images:", len(augmented))

print("\nDATASET INSPECTION COMPLETED!")