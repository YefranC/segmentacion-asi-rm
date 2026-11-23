"""Dataset por corte para la U-Net 2D / 2.5D.

- 2D:   entrada = corte z replicado en 3 canales  -> (3, H, W)
- 2.5D: entrada = cortes (z-1, z, z+1)             -> (3, H, W), con réplica en los bordes

Ambas variantes tienen 3 canales para poder usar un codificador preentrenado en
ImageNet; la única diferencia es el contexto entre cortes. Las imágenes se reducen a
``size`` x ``size`` (por defecto 256) y la máscara de referencia se evalúa luego en la
resolución original (400 x 400).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from . import DATA_DIR


def load_case(case: str, mask_dir: str | Path | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    vol = np.load(DATA_DIR / "volumes" / f"{case}.npz")["norm"].astype(np.float32)
    mask = None
    if mask_dir is not None:
        f = Path(mask_dir) / f"{case}.npy"
        if f.exists():
            mask = (np.load(f) > 0).astype(np.uint8)
    return vol, mask


def stack_slices(vol01: np.ndarray, z: int, mode: str) -> np.ndarray:
    """Devuelve (H, W, 3) float32 según el modo '2d' o '2.5d'."""
    if mode == "2d":
        idx = [z, z, z]
    elif mode == "2.5d":
        n = vol01.shape[0]
        idx = [max(z - 1, 0), z, min(z + 1, n - 1)]
    else:
        raise ValueError(mode)
    return np.stack([vol01[i] for i in idx], axis=-1)


def resize_img(img: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def resize_mask(m: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(m.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)


class SliceDataset(Dataset):
    def __init__(self, cases: list[str], mask_dir: str | Path, mode: str = "2.5d", size: int = 256,
                 transform=None):
        self.mode, self.size, self.transform = mode, size, transform
        self.items: list[tuple[int, int]] = []
        self.vols, self.masks = [], []
        for ci, case in enumerate(cases):
            vol, mask = load_case(case, mask_dir)
            assert mask is not None, f"falta máscara de referencia para {case}"
            self.vols.append(vol)
            self.masks.append(mask)
            self.items += [(ci, z) for z in range(vol.shape[0])]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        ci, z = self.items[i]
        img = resize_img(stack_slices(self.vols[ci], z, self.mode), self.size)
        msk = resize_mask(self.masks[ci][z], self.size)
        if self.transform is not None:
            out = self.transform(image=img, mask=msk)
            img, msk = out["image"], out["mask"]
        img = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float()
        msk = torch.from_numpy(np.ascontiguousarray(msk[None])).float()
        return img, msk


def train_transform():
    import albumentations as A

    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), rotate=(-10, 10),
                 border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0, p=0.7),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),
        A.GaussNoise(std_range=(0.01, 0.04), p=0.2),
    ])


@torch.no_grad()
def predict_volume(model: torch.nn.Module, vol01: np.ndarray, mode: str, size: int = 256,
                   device: str = "cpu", batch: int = 8, tta_flip: bool = False) -> np.ndarray:
    """Probabilidades (z, H, W) a la resolución original del volumen."""
    model.eval()
    n, h, w = vol01.shape
    xs = np.stack([resize_img(stack_slices(vol01, z, mode), size).transpose(2, 0, 1) for z in range(n)])
    probs = []
    for i in range(0, n, batch):
        x = torch.from_numpy(xs[i:i + batch]).float().to(device)
        p = torch.sigmoid(model(x))
        if tta_flip:
            p = 0.5 * (p + torch.sigmoid(model(x.flip(-1))).flip(-1))
        probs.append(p[:, 0].cpu().numpy())
    probs = np.concatenate(probs)
    return np.stack([cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR) for p in probs]).astype(np.float32)
