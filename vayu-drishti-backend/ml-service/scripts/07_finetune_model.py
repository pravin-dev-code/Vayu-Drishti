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

OLD_MODEL = ROOT / "trained_models/cyclone_resnet18.pth"
SAVE_PATH = ROOT / "trained_models/cyclone_resnet18_finetuned.pth"


# 3. Categories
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

        image = Image.open(
            IMAGE_DIR / row["filename"]
        ).convert("RGB")

        image = transform(image)

        category = category_map[row["Category"]]
        wind = float(row["MSWS kts"]) / 100.0

        return (
            image,
            torch.tensor(category, dtype=torch.long),
            torch.tensor(wind, dtype=torch.float32)
        )


# 6. Load dataset
df = pd.read_csv(CSV_PATH)

df["Set"] = df["Set"].astype(str).str.strip().str.lower()
df["Category"] = df["Category"].astype(str).str.strip().str.upper()

df = df.dropna(subset=["filename", "Category", "MSWS kts"])
df = df[df["Category"].isin(category_map.keys())]

train_df = df[df["Set"] == "train"].copy()
val_df = df[df["Set"] == "validation"].copy()

print("Training Images:", len(train_df))
print("Validation Images:", len(val_df))


# 7. Balanced sampling
class_counts = train_df["Category"].value_counts()

sample_weights = train_df["Category"].map(
    lambda category: 1.0 / class_counts[category]
).values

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


# 9. Load previously trained model
model = CycloneResNet(num_classes=6).to(device)

model.load_state_dict(
    torch.load(OLD_MODEL, map_location=device)
)

print("Previous Model Loaded Successfully!")


# 10. Freeze all layers
for param in model.parameters():
    param.requires_grad = False


# Unfreeze ResNet18 Layer4
for param in model.backbone.layer4.parameters():
    param.requires_grad = True


# Unfreeze prediction heads
for param in model.classifier.parameters():
    param.requires_grad = True

for param in model.regressor.parameters():
    param.requires_grad = True


# 11. Loss functions
classification_loss = nn.CrossEntropyLoss()
wind_loss = nn.MSELoss()


# 12. Optimizer
optimizer = torch.optim.Adam([
    {
        "params": model.backbone.layer4.parameters(),
        "lr": 0.0001
    },
    {
        "params": model.classifier.parameters(),
        "lr": 0.0001
    },
    {
        "params": model.regressor.parameters(),
        "lr": 0.0001
    }
])


# 13. Training settings
EPOCHS = 5
PATIENCE = 2

best_val_loss = float("inf")
patience_counter = 0


# 14. Training loop
for epoch in range(EPOCHS):

    model.train()

    # Keep frozen backbone BatchNorm layers in evaluation mode
    model.backbone.eval()

    # Layer4 parameters still receive gradients
    # BatchNorm running statistics remain unchanged

    running_loss = 0

    for images, categories, winds in train_loader:

        images = images.to(device)
        categories = categories.to(device)
        winds = winds.to(device)

        optimizer.zero_grad()

        predicted_category, predicted_wind = model(images)

        loss1 = classification_loss(
            predicted_category, categories
        )

        loss2 = wind_loss(
            predicted_wind.squeeze(1), winds
        )

        loss = loss1 + loss2

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    train_loss = running_loss / len(train_loader)


    # 15. Validation
    model.eval()

    val_loss_total = 0
    correct = 0
    total = 0
    wind_error = 0

    with torch.no_grad():

        for images, categories, winds in val_loader:

            images = images.to(device)
            categories = categories.to(device)
            winds = winds.to(device)

            predicted_category, predicted_wind = model(images)

            loss1 = classification_loss(
                predicted_category, categories
            )

            loss2 = wind_loss(
                predicted_wind.squeeze(1), winds
            )

            val_loss_total += (loss1 + loss2).item()

            predicted_labels = torch.argmax(
                predicted_category, dim=1
            )

            correct += (
                predicted_labels == categories
            ).sum().item()

            total += categories.size(0)

            wind_error += torch.abs(
                predicted_wind.squeeze(1) - winds
            ).sum().item()

    val_loss = val_loss_total / len(val_loader)
    accuracy = (correct / total) * 100
    mae = (wind_error / total) * 100


    # 16. Display results
    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    print(f"Training Loss: {train_loss:.4f}")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {accuracy:.2f}%")
    print(f"Wind Speed MAE: {mae:.2f} knots")


    # 17. Save best model
    if val_loss < best_val_loss:

        best_val_loss = val_loss
        patience_counter = 0

        torch.save(model.state_dict(), SAVE_PATH)

        print("Best Model Saved!")

    else:

        patience_counter += 1
        print("No validation loss improvement.")

    # 18. Early stopping
    if patience_counter >= PATIENCE:

        print("\nEarly Stopping Triggered!")
        break


print("\nFine-tuning Completed!")
print("Best Model:", SAVE_PATH)