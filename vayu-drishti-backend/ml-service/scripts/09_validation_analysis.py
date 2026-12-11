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


# 1. Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)


# 2. Paths
CSV_PATH = ROOT / "datasets/insat_dataset/raw/metadata.csv"

IMAGE_DIR = ROOT / "datasets/insat_dataset/raw/Cropped_cyclone_images"

MODEL_PATH = ROOT / "trained_models/cyclone_resnet18_v2.pth"


# 3. Categories
category_map = {
    "D": 0,
    "DD": 1,
    "CS": 2,
    "SCS": 3,
    "VSCS": 4,
    "SUCS": 5
}

category_names = ["D", "DD", "CS", "SCS", "VSCS", "SUCS"]


# 4. Image transformation
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# 5. Dataset
class CycloneDataset(Dataset):

    def __init__(self, dataframe):
        self.data = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = IMAGE_DIR / row["filename"]

        image = Image.open(image_path).convert("RGB")
        image = transform(image)

        category = category_map[row["Category"]]

        wind = float(row["MSWS kts"])

        return image, category, wind


# 6. Load validation data
df = pd.read_csv(CSV_PATH)

df["Set"] = df["Set"].astype(str).str.strip().str.lower()

df["Category"] = (
    df["Category"].astype(str).str.strip().str.upper()
)

df = df.dropna(
    subset=["filename", "Category", "MSWS kts"]
)

df = df[
    (df["Set"] == "validation") &
    (df["Category"].isin(category_map.keys()))
].copy()

print("Validation Images:", len(df))


# 7. DataLoader
dataset = CycloneDataset(df)

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)


# 8. Load model
model = CycloneResNet(num_classes=6).to(device)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device)
)

model.eval()

print("Fine-tuned Model Loaded Successfully!")


# 9. Prediction
confusion_matrix = np.zeros((6, 6), dtype=int)

correct = 0
total = 0
wind_error = 0

with torch.no_grad():

    for images, categories, winds in loader:

        images = images.to(device)
        categories = categories.to(device)
        winds = winds.to(device)

        predicted_category, predicted_wind = model(images)

        predicted_labels = torch.argmax(
            predicted_category, dim=1
        )

        correct += (
            predicted_labels == categories
        ).sum().item()

        total += categories.size(0)

        predicted_wind = predicted_wind.squeeze(1) * 100

        wind_error += torch.abs(
            predicted_wind - winds
        ).sum().item()

        for actual, predicted in zip(
            categories.cpu().numpy(),
            predicted_labels.cpu().numpy()
        ):

            confusion_matrix[actual][predicted] += 1


# 10. Overall results
accuracy = (correct / total) * 100
mae = wind_error / total

print("\n========== VALIDATION RESULTS ==========")

print(f"Accuracy: {accuracy:.2f}%")
print(f"Wind Speed MAE: {mae:.2f} knots")


# 11. Confusion Matrix
print("\nConfusion Matrix:")
print("Rows = Actual, Columns = Predicted")

print("       ", category_names)
print(confusion_matrix)


# 12. Precision, Recall and F1-score
print("\n========== CATEGORY-WISE RESULTS ==========")

precisions = []
recalls = []
f1_scores = []

for i, category in enumerate(category_names):

    tp = confusion_matrix[i, i]

    actual = confusion_matrix[i, :].sum()

    predicted = confusion_matrix[:, i].sum()

    precision = tp / predicted if predicted > 0 else 0

    recall = tp / actual if actual > 0 else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    if actual == 0:
        print(f"\n{category}: No validation images")
        continue

    precisions.append(precision)
    recalls.append(recall)
    f1_scores.append(f1)

    print(f"\nCategory: {category}")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall: {recall * 100:.2f}%")
    print(f"F1 Score: {f1 * 100:.2f}%")


# 13. Macro results
print("\n========== MACRO RESULTS ==========")

print(f"Precision: {np.mean(precisions) * 100:.2f}%")
print(f"Recall: {np.mean(recalls) * 100:.2f}%")
print(f"F1 Score: {np.mean(f1_scores) * 100:.2f}%")

print("\nValidation Analysis Completed!")