import sys
from pathlib import Path

import torch
import torch.nn as nn
import pandas as pd

from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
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

SAVE_PATH = ROOT / "trained_models/cyclone_resnet18.pth"
SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)


# 3. Category mapping
category_map = {
    "D": 0,
    "DD": 1,
    "CS": 2,
    "SCS": 3,
    "VSCS": 4,
    "SUCS": 5
}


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

        wind_speed = float(row["MSWS kts"]) / 100.0

        return (
            image,
            torch.tensor(category, dtype=torch.long),
            torch.tensor(wind_speed, dtype=torch.float32)
        )


# 6. Load CSV
df = pd.read_csv(CSV_PATH)

df["Set"] = df["Set"].astype(str).str.strip().str.lower()
df["Category"] = df["Category"].astype(str).str.strip().str.upper()

df = df.dropna(subset=["filename", "Category", "MSWS kts"])
df = df[df["Category"].isin(category_map.keys())]

train_df = df[df["Set"] == "train"].copy()
val_df = df[df["Set"] == "validation"].copy()

print("Training Images:", len(train_df))
print("Validation Images:", len(val_df))

print("\nTraining Category Distribution:")
print(train_df["Category"].value_counts())


# 7. Balanced sampling
labels = train_df["Category"].map(category_map).values

class_counts = train_df["Category"].map(
    train_df["Category"].value_counts()
).values

sample_weights = 1.0 / class_counts

sampler = WeightedRandomSampler(
    weights=torch.as_tensor(sample_weights, dtype=torch.double),
    num_samples=6000,
    replacement=True
)


# 8. DataLoaders
train_dataset = CycloneDataset(train_df)
val_dataset = CycloneDataset(val_df)

train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    sampler=sampler,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=16,
    shuffle=False,
    num_workers=0
)


# 9. Model
model = CycloneResNet(num_classes=6).to(device)

# Freeze pretrained backbone
for param in model.backbone.parameters():
    param.requires_grad = False

# Keep backbone BatchNorm statistics unchanged
model.backbone.eval()

# Train classifier and wind-speed regressor
optimizer = torch.optim.Adam(
    list(model.classifier.parameters()) +
    list(model.regressor.parameters()),
    lr=0.001
)

classification_loss = nn.CrossEntropyLoss()
wind_loss = nn.MSELoss()


# 10. Training
EPOCHS = 3

for epoch in range(EPOCHS):

    model.train()
    model.backbone.eval()

    running_loss = 0

    for images, categories, wind_speeds in train_loader:

        images = images.to(device)
        categories = categories.to(device)
        wind_speeds = wind_speeds.to(device)

        optimizer.zero_grad()

        predicted_category, predicted_wind = model(images)

        loss1 = classification_loss(
            predicted_category, categories
        )

        loss2 = wind_loss(
            predicted_wind.squeeze(1), wind_speeds
        )

        loss = loss1 + loss2

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    train_loss = running_loss / len(train_loader)


    # 11. Validation
    model.eval()

    val_running_loss = 0
    correct = 0
    total = 0
    wind_error = 0

    with torch.no_grad():

        for images, categories, wind_speeds in val_loader:

            images = images.to(device)
            categories = categories.to(device)
            wind_speeds = wind_speeds.to(device)

            predicted_category, predicted_wind = model(images)

            loss1 = classification_loss(
                predicted_category, categories
            )

            loss2 = wind_loss(
                predicted_wind.squeeze(1), wind_speeds
            )

            val_running_loss += (loss1 + loss2).item()

            predicted_labels = torch.argmax(
                predicted_category, dim=1
            )

            correct += (
                predicted_labels == categories
            ).sum().item()

            total += categories.size(0)

            wind_error += (
                torch.abs(
                    predicted_wind.squeeze(1) - wind_speeds
                ).sum().item()
            )

    val_loss = val_running_loss / len(val_loader)
    accuracy = (correct / total) * 100
    mae = (wind_error / total) * 100

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    print(f"Training Loss: {train_loss:.4f}")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {accuracy:.2f}%")
    print(f"Wind Speed MAE: {mae:.2f} knots")


# 12. Save model
torch.save(model.state_dict(), SAVE_PATH)

print("\nTraining Completed!")
print("Model Saved Successfully!")
print("Location:", SAVE_PATH)