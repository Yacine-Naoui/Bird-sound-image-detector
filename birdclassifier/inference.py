"""Inference-time helpers used by the GUI.

Kept tiny on purpose: this module is the only data-related code shipped
with the runtime. Training code lives in the Kaggle notebook.
"""
from __future__ import annotations

from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_inference_transform(image_size: int = 224) -> transforms.Compose:
    """Deterministic resize + center-crop + ImageNet normalization."""
    resize = int(image_size * 1.143)
    return transforms.Compose(
        [
            transforms.Resize((resize, resize)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
