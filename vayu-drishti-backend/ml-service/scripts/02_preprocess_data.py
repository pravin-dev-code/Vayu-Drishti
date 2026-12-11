import pandas as pd
import torch

from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# =====================================
# 1. PATH CONFIGURATION
# =====================================

ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = ROOT / "datasets/insat_dataset/raw/metadata.csv"

IMAGE_DIR = ROOT / "datasets/insat_dataset/raw/Cropped_cyclone_images"


# =====================================
# 2. LOAD DATASET
# =====================================

print("\nLoading Dataset...")

df = pd.read_csv(CSV_PATH)

print("Total Images:", len(df))


# =====================================
# 3. CHECK IMAGE PATHS
# =====================================

missing = [
    name for name in df["filename"]
    if not (IMAGE_DIR / name).exists()
]

if missing:
    print("Missing Images:", len(missing))
    print("Examples:", missing[:5])
    raise FileNotFoundError("Some images are missing!")

print("All image paths verified!")


# =====================================
# 4. IMAGE TRANSFORMATION
# =====================================

transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


# =====================================
# 5. CATEGORY ENCODING
# =====================================

category_mapping = {
    "D": 0,
    "DD": 1,
    "CS": 2,
    "SCS": 3,
    "VSCS": 4,
    "SUCS": 5
}


df["Category"] = df["Category"].str.strip().str.upper()

df["Set"] = df["Set"].str.strip().str.lower()

df["MSWS kts"] = pd.to_numeric(
    df["MSWS kts"],
    errors="raise"
)

df["Category_Label"] = df["Category"].map(category_mapping)

if df["Category_Label"].isna().any():
    raise ValueError("Unknown cyclone category found!")


# =====================================
# 6. CREATE CUSTOM DATASET
# =====================================

class CycloneDataset(Dataset):

    def __init__(self, dataframe, image_dir, transform):

        self.df = dataframe.reset_index(drop=True)

        self.image_dir = image_dir

        self.transform = transform

    def __len__(self):

        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_path = self.image_dir / row["filename"]

        image = Image.open(image_path).convert("RGB")

        image = self.transform(image)

        wind_speed = torch.tensor(
            row["MSWS kts"],
            dtype=torch.float32
        )

        category = torch.tensor(
            row["Category_Label"],
            dtype=torch.long
        )

        return image, wind_speed, category


# =====================================
# 7. SPLIT DATASET
# =====================================

train_df = df[df["Set"] == "train"]

val_df = df[df["Set"] == "validation"]

test_df = df[df["Set"] == "test"]


print("\nDataset Split:")

print("Train:", len(train_df))

print("Validation:", len(val_df))

print("Test:", len(test_df))


# =====================================
# 8. CREATE DATASETS
# =====================================

train_dataset = CycloneDataset(
    train_df, IMAGE_DIR, transform
)

val_dataset = CycloneDataset(
    val_df, IMAGE_DIR, transform
)

test_dataset = CycloneDataset(
    test_df, IMAGE_DIR, transform
)


# =====================================
# 9. CREATE DATALOADERS
# =====================================

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)


# =====================================
# 10. TEST PREPROCESSING
# =====================================

images, wind_speed, category = next(iter(train_loader))

print("\nPreprocessing Successful!")

print("Image Batch Shape:", images.shape)

print("Wind Speed Shape:", wind_speed.shape)

print("Category Shape:", category.shape)

print("\nFirst Image Wind Speed:", wind_speed[0].item())

print("First Image Category:", category[0].item())

print("\nALL PREPROCESSING STEPS COMPLETED!")