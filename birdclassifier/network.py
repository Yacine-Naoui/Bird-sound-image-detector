from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
from torchvision import models

# (factory_fn, default_weights_enum, attribute that holds the classifier head, head-replace fn)
_BACKBONES: dict[str, Callable[[bool], nn.Module]] = {
    "efficientnet_b0": lambda pretrained: models.efficientnet_b0(
        weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    ),
    "efficientnet_b3": lambda pretrained: models.efficientnet_b3(
        weights=models.EfficientNet_B3_Weights.DEFAULT if pretrained else None
    ),
    "efficientnet_v2_s": lambda pretrained: models.efficientnet_v2_s(
        weights=models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
    ),
    "resnet50": lambda pretrained: models.resnet50(
        weights=models.ResNet50_Weights.DEFAULT if pretrained else None
    ),
    "convnext_tiny": lambda pretrained: models.convnext_tiny(
        weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
    ),
}


def available_backbones() -> list[str]:
    return list(_BACKBONES)


class BirdClassifier(nn.Module):
    """Transfer-learning classifier wrapping a torchvision backbone."""

    def __init__(
        self,
        num_classes: int = 200,
        backbone: str = "efficientnet_v2_s",
        pretrained: bool = True,
        dropout: float = 0.3,
    ):
        super().__init__()
        if backbone not in _BACKBONES:
            raise ValueError(f"Unknown backbone {backbone!r}. Available: {available_backbones()}")
        self.backbone_name = backbone
        self.num_classes = num_classes

        net = _BACKBONES[backbone](pretrained)
        self.backbone, in_features = self._replace_head(net, backbone, num_classes, dropout)

    @staticmethod
    def _replace_head(
        net: nn.Module, name: str, num_classes: int, dropout: float
    ) -> tuple[nn.Module, int]:
        if name.startswith("efficientnet"):
            in_features = net.classifier[-1].in_features
            net.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_features, num_classes),
            )
        elif name == "resnet50":
            in_features = net.fc.in_features
            net.fc = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_features, num_classes),
            )
        elif name == "convnext_tiny":
            in_features = net.classifier[-1].in_features
            net.classifier[-1] = nn.Linear(in_features, num_classes)
        else:
            raise ValueError(f"Head replacement not implemented for {name}")
        return net, in_features

    def head_parameters(self):
        if self.backbone_name.startswith("efficientnet"):
            return self.backbone.classifier.parameters()
        if self.backbone_name == "resnet50":
            return self.backbone.fc.parameters()
        if self.backbone_name == "convnext_tiny":
            return self.backbone.classifier[-1].parameters()
        raise ValueError(self.backbone_name)

    def backbone_parameters(self):
        head_ids = {id(p) for p in self.head_parameters()}
        return (p for p in self.parameters() if id(p) not in head_ids)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def build_model(num_classes: int = 200, backbone: str = "efficientnet_v2_s", pretrained: bool = True) -> BirdClassifier:
    return BirdClassifier(num_classes=num_classes, backbone=backbone, pretrained=pretrained)
