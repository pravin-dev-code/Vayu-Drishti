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

OUTPUT_DIR = ROOT / "reports"
OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cpu")
BATCH_SIZE = 16

LABEL_MAP = {
    "D": 0,
    "DD": 1,
    "CS": 2,
    "SCS": 3,
    "VSCS": 4,
    "SUCS": 5
}

ID_TO_LABEL = {v: k for k, v in LABEL_MAP.items()}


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

        image_path = IMAGE_DIR / str(row["filename"])

        image = Image.open(image_path).convert("RGB")
        image = transform(image)

        category = LABEL_MAP[row["Category"]]

        return image, category


# Load validation data
df = pd.read_csv(CSV_PATH)

df["Category"] = df["Category"].str.upper().str.strip()
df["Set"] = df["Set"].str.lower().str.strip()
df["Sequence"] = pd.to_numeric(df["Sequence"], errors="coerce")

df = df.dropna(subset=["Sequence", "Category", "filename"])

df = df[
    (df["Set"] == "validation") &
    (df["Sequence"] == 9) &
    (df["Category"].isin(LABEL_MAP))
].copy()

print("Sequence 9 Images:", len(df))

if len(df) == 0:
    raise ValueError("No validation images found for sequence 9.")

dataset = CycloneDataset(df)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# Load model
model = CycloneResNet(num_classes=6)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE)
)

model.to(DEVICE)
model.eval()

print("Model Loaded Successfully!")


# Generate predictions
actual = []
predicted = []
confidence = []

with torch.no_grad():

    for images, labels in loader:

        images = images.to(DEVICE)

        outputs, _ = model(images)

        probabilities = torch.softmax(outputs, dim=1)

        conf, preds = torch.max(probabilities, dim=1)

        actual.extend(labels.numpy())
        predicted.extend(preds.cpu().numpy())
        confidence.extend(conf.cpu().numpy())


# Save predictions
df["Actual"] = [ID_TO_LABEL[x] for x in actual]
df["Predicted"] = [ID_TO_LABEL[x] for x in predicted]
df["Confidence"] = np.round(confidence, 4)

df["Correct"] = df["Actual"] == df["Predicted"]


# Overall accuracy
accuracy = df["Correct"].mean() * 100

print("\n========== SEQUENCE 9 RESULTS ==========")
print("Images:", len(df))
print("Correct Predictions:", df["Correct"].sum())
print("Incorrect Predictions:", (~df["Correct"]).sum())
print("Accuracy:", round(accuracy, 2), "%")


# Confusion matrix
labels = list(LABEL_MAP.keys())

matrix = pd.crosstab(
    pd.Categorical(df["Actual"], categories=labels),
    pd.Categorical(df["Predicted"], categories=labels),
    rownames=["Actual"],
    colnames=["Predicted"],
    dropna=False
)

print("\n========== CONFUSION MATRIX ==========")
print(matrix)


# Category-wise accuracy
print("\n========== CATEGORY-WISE RESULTS ==========")

for category in labels:

    category_df = df[df["Actual"] == category]

    if len(category_df) == 0:
        continue

    category_accuracy = category_df["Correct"].mean() * 100

    print(
        category,
        "| Images:", len(category_df),
        "| Accuracy:", round(category_accuracy, 2), "%"
    )


# Most common prediction errors
print("\n========== PREDICTION DISTRIBUTION ==========")
print(df["Predicted"].value_counts())


# Misclassified images
errors = df[~df["Correct"]]

print("\n========== FIRST 20 MISCLASSIFIED IMAGES ==========")

print(
    errors[
        ["filename", "Actual", "Predicted", "Confidence"]
    ].head(20).to_string(index=False)
)


# Save complete report
output_path = OUTPUT_DIR / "sequence_9_error_analysis.csv"

df[
    ["Sequence", "filename", "Actual",
     "Predicted", "Confidence", "Correct"]
].to_csv(output_path, index=False)

print("\nReport saved:", output_path)
print("\nSequence 9 Analysis Completed!")