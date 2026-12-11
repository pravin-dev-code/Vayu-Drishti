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


# Configuration
CSV_PATH = ROOT / "datasets/insat_dataset/raw/metadata.csv"
IMAGE_DIR = ROOT / "datasets/insat_dataset/raw/Cropped_cyclone_images"
MODEL_PATH = ROOT / "trained_models/cyclone_resnet18_finetuned.pth"

DEVICE = torch.device("cpu")
BATCH_SIZE = 32

LABEL_MAP = {
    "D": 0,
    "DD": 1,
    "CS": 2,
    "SCS": 3,
    "VSCS": 4,
    "SUCS": 5
}


# Image transformation
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Dataset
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

        category = LABEL_MAP[row["Category"]]

        return image, category


# Load validation data
df = pd.read_csv(CSV_PATH)

df["Category"] = df["Category"].str.upper().str.strip()
df["Set"] = df["Set"].str.lower().str.strip()

df = df.dropna(subset=["Sequence", "Category", "filename"])

df = df[
    (df["Set"] == "validation") &
    (df["Category"].isin(LABEL_MAP))
].copy()

dataset = CycloneDataset(df)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Validation Images:", len(dataset))


# Load model
model = CycloneResNet(num_classes=6)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE)
)

model.to(DEVICE)
model.eval()

print("Model Loaded Successfully!")


# Predict
all_actual = []
all_predicted = []

with torch.no_grad():

    for images, categories in loader:

        images = images.to(DEVICE)

        category_output, _ = model(images)

        predictions = torch.argmax(category_output, dim=1)

        all_actual.extend(categories.numpy())
        all_predicted.extend(predictions.cpu().numpy())


df["Actual"] = all_actual
df["Predicted"] = all_predicted

df["Correct"] = (
    df["Actual"] == df["Predicted"]
)


# Sequence-wise evaluation
print("\n========== SEQUENCE-WISE RESULTS ==========")

results = []

for sequence, group in df.groupby("Sequence"):

    accuracy = group["Correct"].mean() * 100

    results.append({
        "Sequence": sequence,
        "Images": len(group),
        "Accuracy": round(accuracy, 2)
    })

results_df = pd.DataFrame(results)

print(
    results_df
    .sort_values("Accuracy", ascending=False)
    .to_string(index=False)
)


# Overall result
print("\n========== OVERALL VALIDATION RESULT ==========")

print(
    "Accuracy:",
    round(df["Correct"].mean() * 100, 2),
    "%"
)

print("\nSequence Evaluation Completed!")