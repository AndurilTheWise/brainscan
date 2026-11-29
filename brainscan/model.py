"""Transfer learning: reuse a network pretrained on ImageNet (1.2M photos).

Its early layers already detect edges, textures and shapes. We swap the final
1000-class layer for a single output (tumor logit) and fine-tune on MRIs.
This works far better than training from scratch on ~3k images.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision import models


def build_model(pretrained: bool = True) -> nn.Module:
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 1)   # one logit: P(tumor) after sigmoid
    return model


def load_model(checkpoint: Path) -> nn.Module:
    if not checkpoint.exists():
        raise FileNotFoundError(f"No checkpoint at {checkpoint}. Train first.")
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.eval()
