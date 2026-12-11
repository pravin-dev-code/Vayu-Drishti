import sys
from pathlib import Path

import torch
import pandas as pd
import numpy as np

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from models.cyclone_model import CycloneResNet


# ---------------- CONFIGURATION ----------------

CSV_PATH = ROOT / "datasets/insat_dataset/raw/metadata.csv"

IMAGE_DIR = ROOT / "datasets/insat_dataset/raw/Cropped_cyclone_images"

MODEL_PATH = ROOT / "trained_models/cyclone_resnet18_finetuned.pth"

BATCH_SIZE = 32

DEVICE = torch.device("cpu")

CATEGORIES = ["D", "DD", "CS", "SCS", "VSCS", "SUCS"]

LABEL_MAP = {
    "D": 0,
    "DD": 1,
    "CS": 2,
    "SCS": 3,
    "VSCS": 4,
    "SUCS": 5
}


# ---------------- IMAGE TRANSFORM ----------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ---------------- DATASET ----------------

class CycloneDataset(Dataset):

    def __init__(self, dataframe):
        self.df = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_path = IMAGE_DIR / row["filename"]

        image = Image.open(image_path).convert("RGB")
        image = transform(image)

        wind = float(row["MSWS kts"])
        category = LABEL_MAP[row["Category"]]

        return image, wind, category


# ---------------- LOAD DATA ----------------

df = pd.read_csv(CSV_PATH)

df["Category"] = df["Category"].str.upper().str.strip()
df["MSWS kts"] = pd.to_numeric(df["MSWS kts"], errors="coerce")

df = df.dropna(subset=["Category", "MSWS kts", "filename"])

df = df[df["Set"].str.lower() == "validation"]
df = df[df["Category"].isin(CATEGORIES)]

dataset = CycloneDataset(df)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Validation Images:", len(dataset))


# ---------------- LOAD MODEL ----------------

model = CycloneResNet(num_classes=6)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE)
)

model.to(DEVICE)
model.eval()

print("Model Loaded Successfully!")


# ---------------- PREDICTIONS ----------------

actual_categories = []
predicted_categories = []

actual_winds = []
predicted_winds = []

with torch.no_grad():

    for images, winds, categories in loader:

        images = images.to(DEVICE)

        category_output, wind_output = model(images)

        predicted_category = torch.argmax(
            category_output, dim=1
        )

        predicted_wind = wind_output.squeeze(1) * 100

        actual_categories.extend(categories.numpy())
        predicted_categories.extend(predicted_category.cpu().numpy())

        actual_winds.extend(winds.numpy())
        predicted_winds.extend(predicted_wind.cpu().numpy())


actual_categories = np.array(actual_categories)
predicted_categories = np.array(predicted_categories)

actual_winds = np.array(actual_winds)
predicted_winds = np.array(predicted_winds)


# ---------------- WIND TO CATEGORY ----------------

def wind_to_category(wind):

    if wind < 27.5:
        return 0
    elif wind < 32.5:
        return 1
    elif wind < 47.5:
        return 2
    elif wind < 62.5:
        return 3
    elif wind < 117.5:
        return 4
    else:
        return 5


wind_categories = np.array([
    wind_to_category(wind)
    for wind in predicted_winds
])


# ---------------- RESULTS ----------------

print("\n========== WIND SPEED ANALYSIS ==========")

print(
    "Wind Speed MAE:",
    round(np.mean(np.abs(actual_winds - predicted_winds)), 2),
    "knots"
)

print("\n========== CATEGORY COMPARISON ==========")

classification_accuracy = np.mean(
    actual_categories == predicted_categories
) * 100

wind_category_accuracy = np.mean(
    actual_categories == wind_categories
) * 100

print("Classification Head Accuracy:",
      round(classification_accuracy, 2), "%")

print("Wind-Derived Category Accuracy:",
      round(wind_category_accuracy, 2), "%")


# ---------------- CATEGORY-WISE WIND RESULTS ----------------

print("\n========== CATEGORY-WISE WIND RESULTS ==========")

for category, index in LABEL_MAP.items():

    mask = actual_categories == index

    if np.sum(mask) == 0:
        continue

    mae = np.mean(
        np.abs(actual_winds[mask] - predicted_winds[mask])
    )

    avg_actual = np.mean(actual_winds[mask])
    avg_predicted = np.mean(predicted_winds[mask])

    print(f"\n{category}")
    print("Images:", np.sum(mask))
    print("Actual Average Wind:", round(avg_actual, 2))
    print("Predicted Average Wind:", round(avg_predicted, 2))
    print("Wind MAE:", round(mae, 2))


print("\nAnalysis Completed!")