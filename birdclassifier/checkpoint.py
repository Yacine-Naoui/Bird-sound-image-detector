from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .network import BirdClassifier, build_model

CHECKPOINT_VERSION = 1


def save_checkpoint(
    path: str | Path,
    model: BirdClassifier,
    classes: list[str],
    extra: dict[str, Any] | None = None,
) -> None:
    payload = {
        "version": CHECKPOINT_VERSION,
        "state_dict": model.state_dict(),
        "backbone": model.backbone_name,
        "num_classes": model.num_classes,
        "classes": list(classes),
        "extra": extra or {},
    }
    torch.save(payload, path)


def load_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
    backbone_override: str | None = None,
    num_classes_override: int | None = None,
) -> tuple[BirdClassifier, list[str], dict[str, Any]]:
    """Load a model and metadata.

    Handles both new (dict) and legacy (raw state_dict) checkpoint formats.
    """
    payload = torch.load(path, map_location=device, weights_only=False)

    if isinstance(payload, dict) and "state_dict" in payload:
        backbone = backbone_override or payload.get("backbone", "efficientnet_b0")
        num_classes = num_classes_override or payload.get("num_classes", 200)
        classes = list(payload.get("classes") or [])
        state_dict = payload["state_dict"]
        meta = payload.get("extra", {}) or {}
    else:
        # legacy: raw state_dict
        backbone = backbone_override or "efficientnet_b0"
        num_classes = num_classes_override or 200
        classes = []
        state_dict = payload
        meta = {}

    model = build_model(num_classes=num_classes, backbone=backbone, pretrained=False)
    model.load_state_dict(state_dict)
    model.to(device).eval()
    return model, classes, meta
