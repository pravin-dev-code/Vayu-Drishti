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

# 3. Category mapping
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


# 5. Test Dataset
class CycloneTestDataset(Dataset):

    def __init__(self, dataframe):
        self.data = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = IMAGE_DIR / row["filename"]

        image = Image.open(image_path).convert("RGB")
        image = transform(image)

        category = category_map[row["Category"].strip().upper()]
        wind_speed = float(row["MSWS kts"])

        return image, category, wind_speed


# 6. Load CSV
df = pd.read_csv(CSV_PATH)

df["Set"] = df["Set"].astype(str).str.strip().str.lower()
df["Category"] = df["Category"].astype(str).str.strip().str.upper()

df = df[df["Set"] == "test"].copy()
df = df.dropna(subset=["filename", "Category", "MSWS kts"])
df = df[df["Category"].isin(category_map.keys())]

print("Test Images:", len(df))


# 7. DataLoader
test_dataset = CycloneTestDataset(df)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)


# 8. Load trained model
model = CycloneResNet(num_classes=6).to(device)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device)
)

model.eval()

print("Trained Model Loaded Successfully!")


# 9. Evaluation
correct = 0
total = 0

total_wind_error = 0

confusion_matrix = np.zeros((6, 6), dtype=int)

with torch.no_grad():

    for images, categories, wind_speeds in test_loader:

        images = images.to(device)
        categories = categories.to(device)

        predicted_category, predicted_wind = model(images)

        predicted_labels = torch.argmax(predicted_category, dim=1)

        correct += (predicted_labels == categories).sum().item()
        total += categories.size(0)

        # Convert normalized wind prediction into knots
        predicted_wind = predicted_wind.squeeze() * 100

        wind_error = torch.abs(predicted_wind - wind_speeds.to(device))

        total_wind_error += wind_error.sum().item()

        for actual, predicted in zip(
            categories.cpu().numpy(),
            predicted_labels.cpu().numpy()
        ):
            confusion_matrix[actual][predicted] += 1


# 10. Results
accuracy = (correct / total) * 100
mae = total_wind_error / total

print("\n========== MODEL EVALUATION ==========")

print(f"Test Images: {total}")
print(f"Classification Accuracy: {accuracy:.2f}%")
print(f"Wind Speed MAE: {mae:.2f} knots")

print("\nConfusion Matrix:")
print("Rows = Actual, Columns = Predicted")

print("       ", category_names)

print(confusion_matrix)

print("\n======================================")