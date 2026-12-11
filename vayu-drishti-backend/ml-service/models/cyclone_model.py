import torch
import torch.nn as nn

from torchvision.models import resnet18, ResNet18_Weights


class CycloneResNet(nn.Module):

    def __init__(self, num_classes=6):

        super().__init__()

        # Load pretrained ResNet18
        self.backbone = resnet18(
            weights=ResNet18_Weights.DEFAULT
        )

        # Extract feature size
        num_features = self.backbone.fc.in_features

        # Remove original classification layer
        self.backbone.fc = nn.Identity()

        # Cyclone classification
        self.classifier = nn.Linear(
            num_features, num_classes
        )

        # Wind speed prediction
        self.regressor = nn.Sequential(
            nn.Linear(num_features, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x):

        features = self.backbone(x)

        category = self.classifier(features)

        wind_speed = self.regressor(features)

        return category, wind_speed