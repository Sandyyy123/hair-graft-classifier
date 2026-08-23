"""Model definition.

Default is a compact pure-torch CNN so the repo runs anywhere (no torchvision
needed). If torchvision IS installed, `build_model(backbone="efficientnet_b0")`
returns a transfer-learning backbone -- the recommended choice on the real data,
where an ImageNet-pretrained EfficientNet/ResNet fine-tunes to a small medical
dataset far better than a CNN trained from scratch.
"""
import torch
import torch.nn as nn

from .config import CHANNELS, NUM_CLASSES


class GraftCNN(nn.Module):
    """Small, dependency-free CNN: 4 conv blocks + global pool + head."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )
        self.features = nn.Sequential(
            block(CHANNELS, 32), block(32, 64), block(64, 128), block(128, 128),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


def build_model(backbone: str = "cnn", num_classes: int = NUM_CLASSES) -> nn.Module:
    if backbone == "cnn":
        return GraftCNN(num_classes)
    try:
        import torchvision
        if backbone == "efficientnet_b0":
            m = torchvision.models.efficientnet_b0(weights="DEFAULT")
            m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
            return m
        if backbone == "resnet18":
            m = torchvision.models.resnet18(weights="DEFAULT")
            m.fc = nn.Linear(m.fc.in_features, num_classes)
            return m
    except Exception as e:
        print(f"[model] torchvision backbone '{backbone}' unavailable ({e}); using pure-torch CNN.")
    return GraftCNN(num_classes)
