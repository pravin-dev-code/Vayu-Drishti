import sys
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from models.cyclone_model import CycloneResNet


# --------------------------------------------------
# 1. Reproducibility
# --------------------------------------------------

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# --------------------------------------------------
# 2. Device and paths
# --------------------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

CSV_PATH = ROOT / "datasets/insat_dataset/raw/metadata.csv"

IMAGE_DIR = ROOT / "datasets/insat_dataset/raw/Cropped_cyclone_images"

OLD_MODEL = ROOT / "trained_models/cyclone_resnet18_finetuned.pth"

SAVE_PATH = ROOT / "trained_models/cyclone_resnet18_v2.pth"


# --------------------------------------------------
# 3. Categories
# --------------------------------------------------

category_map = {
    "D": 0,
    "DD": 1,
    "CS": 2,
    "SCS": 3,
    "VSCS": 4,
    "SUCS": 5
}


# --------------------------------------------------
# 4. Image transformation
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# 5. Dataset
# --------------------------------------------------

class CycloneDataset(Dataset):

    def __init__(self, dataframe):
        self.data = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = IMAGE_DIR / str(row["filename"])

        image = Image.open(image_path).convert("RGB")

        image = transform(image)

        category = category_map[row["Category"]]

        wind = float(row["MSWS kts"]) / 100.0

        return (
            image,
            torch.tensor(category, dtype=torch.long),
            torch.tensor(wind, dtype=torch.float32)
        )


# --------------------------------------------------
# 6. Load dataset
# --------------------------------------------------

df = pd.read_csv(CSV_PATH)

df["Set"] = df["Set"].astype(str).str.strip().str.lower()

df["Category"] = df["Category"].astype(str).str.strip().str.upper()

df["Sequence"] = pd.to_numeric(
    df["Sequence"], errors="coerce"
)

df["MSWS kts"] = pd.to_numeric(
    df["MSWS kts"], errors="coerce"
)

df = df.dropna(
    subset=["filename", "Category", "MSWS kts", "Sequence"]
)

df = df[df["Category"].isin(category_map.keys())]

train_df = df[df["Set"] == "train"].copy()

val_df = df[df["Set"] == "validation"].copy()

print("Training Images:", len(train_df))
print("Validation Images:", len(val_df))

print("Training Sequences:", train_df["Sequence"].nunique())


# --------------------------------------------------
# 7. Category + sequence-aware sampling
# --------------------------------------------------

class_counts = train_df["Category"].value_counts()

sequence_counts = train_df["Sequence"].value_counts()

class_weights = train_df["Category"].map(
    lambda x: 1.0 / np.sqrt(class_counts[x])
)

sequence_weights = train_df["Sequence"].map(
    lambda x: 1.0 / np.sqrt(sequence_counts[x])
)

sample_weights = class_weights * sequence_weights

sampler = WeightedRandomSampler(
    weights=torch.as_tensor(
        sample_weights.values,
        dtype=torch.double
    ),
    num_samples=6000,
    replacement=True
)

print("Category and sequence-aware sampling enabled.")


# --------------------------------------------------
# 8. DataLoaders
# --------------------------------------------------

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


# --------------------------------------------------
# 9. Load previous best model
# --------------------------------------------------

model = CycloneResNet(num_classes=6).to(device)

model.load_state_dict(
    torch.load(OLD_MODEL, map_location=device)
)

print("Previous best model loaded successfully!")


# --------------------------------------------------
# 10. Freeze and unfreeze layers
# --------------------------------------------------

for param in model.parameters():
    param.requires_grad = False


# Unfreeze layer3 and layer4

for param in model.backbone.layer3.parameters():
    param.requires_grad = True

for param in model.backbone.layer4.parameters():
    param.requires_grad = True


# Unfreeze classification head

for param in model.classifier.parameters():
    param.requires_grad = True


# Unfreeze regression head

for param in model.regressor.parameters():
    param.requires_grad = True


# --------------------------------------------------
# 11. Loss functions
# --------------------------------------------------

classification_loss = nn.CrossEntropyLoss()

wind_loss = nn.MSELoss()

WIND_LOSS_WEIGHT = 10.0


# --------------------------------------------------
# 12. Optimizer
# --------------------------------------------------

optimizer = torch.optim.Adam([

    {
        "params": model.backbone.layer3.parameters(),
        "lr": 0.00001
    },

    {
        "params": model.backbone.layer4.parameters(),
        "lr": 0.00005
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


# --------------------------------------------------
# 13. Training settings
# --------------------------------------------------

EPOCHS = 8

PATIENCE = 3

best_val_loss = float("inf")

patience_counter = 0


# --------------------------------------------------
# 14. Training loop
# --------------------------------------------------

for epoch in range(EPOCHS):

    model.train()

    # Keep BatchNorm running statistics fixed

    model.backbone.eval()

    running_loss = 0

    for images, categories, winds in train_loader:

        images = images.to(device)

        categories = categories.to(device)

        winds = winds.to(device)

        optimizer.zero_grad()

        predicted_category, predicted_wind = model(images)

        loss1 = classification_loss(
            predicted_category,
            categories
        )

        loss2 = wind_loss(
            predicted_wind.squeeze(1),
            winds
        )

        # Give regression loss more importance

        loss = loss1 + WIND_LOSS_WEIGHT * loss2

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    train_loss = running_loss / len(train_loader)


    # --------------------------------------------------
    # 15. Validation
    # --------------------------------------------------

    model.eval()

    val_loss_total = 0

    category_loss_total = 0

    regression_loss_total = 0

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
                predicted_category,
                categories
            )

            loss2 = wind_loss(
                predicted_wind.squeeze(1),
                winds
            )

            loss = loss1 + WIND_LOSS_WEIGHT * loss2

            val_loss_total += loss.item()

            category_loss_total += loss1.item()

            regression_loss_total += loss2.item()

            predicted_labels = torch.argmax(
                predicted_category,
                dim=1
            )

            correct += (
                predicted_labels == categories
            ).sum().item()

            total += categories.size(0)

            wind_error += torch.abs(
                predicted_wind.squeeze(1) - winds
            ).sum().item()


    val_loss = val_loss_total / len(val_loader)

    avg_category_loss = category_loss_total / len(val_loader)

    avg_regression_loss = regression_loss_total / len(val_loader)

    accuracy = (correct / total) * 100

    mae = (wind_error / total) * 100


    # --------------------------------------------------
    # 16. Display results
    # --------------------------------------------------

    print(f"\n========== EPOCH {epoch + 1}/{EPOCHS} ==========")

    print(f"Training Loss: {train_loss:.4f}")

    print(f"Validation Loss: {val_loss:.4f}")

    print(f"Classification Loss: {avg_category_loss:.4f}")

    print(f"Regression Loss: {avg_regression_loss:.4f}")

    print(f"Validation Accuracy: {accuracy:.2f}%")

    print(f"Wind Speed MAE: {mae:.2f} knots")


    # --------------------------------------------------
    # 17. Save best model
    # --------------------------------------------------

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        patience_counter = 0

        torch.save(model.state_dict(), SAVE_PATH)

        print("Best V2 Model Saved!")

    else:

        patience_counter += 1

        print("No validation improvement.")


    # --------------------------------------------------
    # 18. Early stopping
    # --------------------------------------------------

    if patience_counter >= PATIENCE:

        print("\nEarly stopping triggered.")

        break


print("\nV2 Training Completed!")

print("Best Model:", SAVE_PATH)