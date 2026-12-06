"""MobileNetV2 model for Oxford-IIIT Pet classification."""

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2


NUM_CLASSES = 37

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class Normalize(nn.Module):
    """Normalize input images using ImageNet statistics."""

    def __init__(self):
        super().__init__()

        mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)

        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x):
        """Normalize input tensor."""
        return (x - self.mean) / self.std


def create_model():
    """Create a pretrained MobileNetV2 for pet classification."""

    weights = MobileNet_V2_Weights.IMAGENET1K_V1
    backbone = mobilenet_v2(weights=weights)

    for param in backbone.features.parameters():
        param.requires_grad = False

    in_features = backbone.classifier[1].in_features
    backbone.classifier[1] = nn.Linear(in_features, NUM_CLASSES)

    model = nn.Sequential(
        Normalize(),
        backbone,
    )

    return model
