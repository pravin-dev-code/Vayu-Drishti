import torch
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from models.cyclone_model import CycloneResNet

# CPU device
device = torch.device("cpu")

# Create model
model = CycloneResNet(num_classes=6)

model.to(device)

# Sample satellite image
sample = torch.randn(1, 3, 224, 224)

# Prediction
with torch.no_grad():

    category, wind = model(sample)

print("Model Created Successfully!")

print("Category Output:", category.shape)

print("Wind Speed Output:", wind.shape)

print("Device:", device)