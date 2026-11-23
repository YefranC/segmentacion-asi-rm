"""U-Net (Ronneberger et al., 2015) con codificador ResNet preentrenado en ImageNet,
implementada con segmentation_models_pytorch (Iakubovskii, 2019)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_unet(encoder: str = "resnet18", pretrained: bool = True,
               decoder_channels=(128, 64, 32, 16, 16)) -> nn.Module:
    import segmentation_models_pytorch as smp

    return smp.Unet(
        encoder_name=encoder,
        encoder_weights="imagenet" if pretrained else None,
        in_channels=3,
        classes=1,
        decoder_channels=tuple(decoder_channels),
    )


class DiceBCELoss(nn.Module):
    """BCE + Dice suave (Milletari et al., 2016): la BCE estabiliza el inicio del
    entrenamiento y el término Dice compensa el desbalance (la ASI ocupa ~1-2 % del corte)."""

    def __init__(self, w_bce: float = 0.5, smooth: float = 1.0):
        super().__init__()
        self.w_bce, self.smooth = w_bce, smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, target)
        p = torch.sigmoid(logits)
        inter = (p * target).sum()
        dice = 1 - (2 * inter + self.smooth) / (p.sum() + target.sum() + self.smooth)
        return self.w_bce * bce + (1 - self.w_bce) * dice
