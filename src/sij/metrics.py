"""Métricas de segmentación (Taha & Hanbury, 2015; Maier-Hein et al., 2024).

Dice (métrica principal), IoU, sensibilidad, precisión y distancia de Hausdorff al
percentil 95 (HD95). Como el dataset no publica el espaciado de vóxel, HD95 se calcula
corte a corte en píxeles del plano (2D) y se promedia sobre los cortes donde ambas
máscaras tienen contenido.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def _counts(pred: np.ndarray, ref: np.ndarray):
    p, r = pred.astype(bool), ref.astype(bool)
    tp = np.logical_and(p, r).sum()
    fp = np.logical_and(p, ~r).sum()
    fn = np.logical_and(~p, r).sum()
    return int(tp), int(fp), int(fn)


def dice(pred, ref, empty_value: float = 1.0) -> float:
    tp, fp, fn = _counts(pred, ref)
    den = 2 * tp + fp + fn
    return empty_value if den == 0 else 2 * tp / den


def iou(pred, ref, empty_value: float = 1.0) -> float:
    tp, fp, fn = _counts(pred, ref)
    den = tp + fp + fn
    return empty_value if den == 0 else tp / den


def sensitivity(pred, ref) -> float:
    tp, _, fn = _counts(pred, ref)
    return float("nan") if tp + fn == 0 else tp / (tp + fn)


def precision(pred, ref) -> float:
    tp, fp, _ = _counts(pred, ref)
    return float("nan") if tp + fp == 0 else tp / (tp + fp)


def _surface(m: np.ndarray) -> np.ndarray:
    return m & ~ndi.binary_erosion(m, iterations=1, border_value=0)


def hd95_2d(pred: np.ndarray, ref: np.ndarray) -> float:
    """HD95 simétrica entre dos máscaras 2D (en píxeles). NaN si alguna está vacía."""
    p, r = pred.astype(bool), ref.astype(bool)
    if not p.any() or not r.any():
        return float("nan")
    sp, sr = _surface(p), _surface(r)
    dt_r = ndi.distance_transform_edt(~sr)
    dt_p = ndi.distance_transform_edt(~sp)
    d = np.concatenate([dt_r[sp], dt_p[sr]])
    return float(np.percentile(d, 95))


def hd95_volume(pred: np.ndarray, ref: np.ndarray) -> float:
    vals = [hd95_2d(pred[z], ref[z]) for z in range(ref.shape[0])
            if pred[z].any() and ref[z].any()]
    return float(np.mean(vals)) if vals else float("nan")


def all_metrics(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    """Métricas a nivel de volumen (todos los vóxeles agrupados)."""
    return {
        "dice": dice(pred, ref),
        "iou": iou(pred, ref),
        "sensibilidad": sensitivity(pred, ref),
        "precision": precision(pred, ref),
        "hd95_px": hd95_volume(pred, ref),
        "vox_pred": int(pred.astype(bool).sum()),
        "vox_ref": int(ref.astype(bool).sum()),
    }
