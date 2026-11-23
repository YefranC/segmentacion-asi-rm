"""Entrenamiento y evaluación de la U-Net con particiones a nivel de paciente."""
from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi
from torch.utils.data import DataLoader

from .data import SliceDataset, load_case, predict_volume, train_transform
from .metrics import all_metrics, dice
from .model import DiceBCELoss, build_unet


@dataclass
class TrainConfig:
    mode: str = "2.5d"            # "2d" | "2.5d"
    encoder: str = "resnet18"
    pretrained: bool = True
    size: int = 256
    epochs: int = 40
    patience: int = 10            # early stopping sobre el Dice de validación
    lr: float = 5e-4
    weight_decay: float = 1e-4
    batch_size: int = 8
    seed: int = 42
    threads: int = 12
    decoder_channels: tuple = field(default=(128, 64, 32, 16, 16))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_folds(cases: list[str], k: int, seed: int) -> list[list[str]]:
    rng = np.random.default_rng(seed)
    perm = [str(c) for c in rng.permutation(cases)]
    return [sorted(perm[i::k], key=lambda c: int(c.split("_")[1])) for i in range(k)]


def postprocess(prob: np.ndarray, thr: float = 0.5, min_vox: int = 200, keep: int = 2) -> np.ndarray:
    """Binariza y conserva las ``keep`` componentes 3D más grandes (>= min_vox vóxeles)."""
    m = prob > thr
    lab, n = ndi.label(m)
    if n == 0:
        return m
    sizes = ndi.sum(m, lab, range(1, n + 1))
    order = np.argsort(sizes)[::-1][:keep]
    keep_ids = [i + 1 for i in order if sizes[i] >= min_vox]
    return np.isin(lab, keep_ids)


def case_metrics(pred: np.ndarray, ref_labels: np.ndarray) -> dict:
    """Métricas de volumen + por articulación (mitad izquierda/derecha de la imagen) +
    detección por corte (¿el corte contiene ASI?)."""
    ref = ref_labels > 0
    out = all_metrics(pred, ref)
    mid = pred.shape[2] // 2
    left = np.zeros_like(pred)
    left[:, :, :mid] = True
    out["dice_L"] = dice(pred & left, ref_labels == 1)
    out["dice_R"] = dice(pred & ~left, ref_labels == 2)
    has_ref = ref.any(axis=(1, 2))
    has_pred = pred.sum(axis=(1, 2)) >= 50
    out["corte_acc"] = float((has_ref == has_pred).mean())
    out["corte_sens"] = float((has_pred & has_ref).sum() / max(has_ref.sum(), 1))
    out["corte_espec"] = float((~has_pred & ~has_ref).sum() / max((~has_ref).sum(), 1))
    return out


def train_model(cfg: TrainConfig, train_cases: list[str], val_cases: list[str], mask_dir: Path,
                out_dir: Path, log=print) -> tuple[torch.nn.Module, pd.DataFrame]:
    """Entrena con early stopping (Dice de validación). Si ``val_cases`` está vacío se
    entrena exactamente ``cfg.epochs`` épocas (modelo final)."""
    seed_everything(cfg.seed)
    torch.set_num_threads(cfg.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = SliceDataset(train_cases, mask_dir, cfg.mode, cfg.size, transform=train_transform())
    g = torch.Generator().manual_seed(cfg.seed)
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0, generator=g, drop_last=True)
    val = [(c, *load_case(c, mask_dir)) for c in val_cases]

    model = build_unet(cfg.encoder, cfg.pretrained, cfg.decoder_channels).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=4, min_lr=1e-5)
    loss_fn = DiceBCELoss()

    hist, best, best_ep, wait = [], -1.0, 0, 0
    for ep in range(1, cfg.epochs + 1):
        t0 = time.time()
        model.train()
        tot = 0.0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * x.size(0)
        row = {"epoch": ep, "train_loss": tot / (len(dl) * cfg.batch_size), "lr": opt.param_groups[0]["lr"]}
        if val:
            model.eval()
            vl, vd = [], []
            with torch.no_grad():
                for _, vol, msk in val:
                    prob = predict_volume(model, vol, cfg.mode, cfg.size, device)
                    vd.append(dice(prob > 0.5, msk > 0))
                    p = np.clip(prob, 1e-6, 1 - 1e-6)
                    vl.append(float(-(msk * np.log(p) + (1 - msk) * np.log(1 - p)).mean()))
            row.update({"val_bce": float(np.mean(vl)), "val_dice": float(np.mean(vd))})
            sched.step(row["val_dice"])
            if row["val_dice"] > best:
                best, best_ep, wait = row["val_dice"], ep, 0
                torch.save(model.state_dict(), out_dir / "best.pt")
            else:
                wait += 1
        row["seg"] = round(time.time() - t0, 1)
        hist.append(row)
        log(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
        if val and wait >= cfg.patience:
            log(f"early stopping en la época {ep} (mejor época {best_ep}, Dice val {best:.4f})")
            break
    if val:
        model.load_state_dict(torch.load(out_dir / "best.pt", weights_only=True))
    else:
        torch.save(model.state_dict(), out_dir / "best.pt")
    h = pd.DataFrame(hist)
    h.attrs["best_epoch"] = best_ep if val else cfg.epochs
    h.to_csv(out_dir / "history.csv", index=False)
    (out_dir / "config.json").write_text(pd.Series(asdict(cfg)).to_json(indent=1), encoding="utf-8")
    return model, h
