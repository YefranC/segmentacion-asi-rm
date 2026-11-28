"""Análisis adicionales de la U-Net 2.5D: calibración de las probabilidades y aumento en la inferencia (TTA).

Usa las probabilidades de prueba guardadas por la validación cruzada (cada paciente con el modelo que no lo vio).

Calibración (los 9 pacientes): diagrama de fiabilidad con 10 tramos y error de calibración esperado (ECE).
TTA con volteo horizontal: solo en los pacientes cuyo volumen está disponible (data/volumes o, si no se han
descargado los datos, los ejemplos de app/examples), con los pesos desplegados de la partición que no vio a
cada paciente. Es un análisis exploratorio: no se usa para elegir nada.

Salidas: results/tables/calibration_25d.csv           (por tramo de probabilidad)
         results/tables/calibration_25d_summary.csv   (ECE)
         results/tables/tta_25d.csv                   (Dice con y sin TTA por paciente)
         results/tables/tta_25d_summary.csv           (cambio medio, IC 95 % y Wilcoxon)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sij.data import predict_volume  # noqa: E402
from sij.io import load_nifti, normalize_volume, read_raw_volume  # noqa: E402
from sij.metrics import dice  # noqa: E402
from sij.train import postprocess  # noqa: E402

DATA, TAB = ROOT / "data", ROOT / "results" / "tables"
CV = ROOT / "results" / "cv" / "25d"
CASES = [f"SIJ_{i}" for i in range(1, 10)]
N_BINS = 10


def load_norm(case: str) -> np.ndarray | None:
    f = DATA / "volumes" / f"{case}.npz"
    if f.exists():
        return np.load(f)["norm"].astype(np.float32)
    ex = ROOT / "app" / "examples"
    if (ex / f"{case}.nii.gz").exists():
        return normalize_volume(load_nifti(ex / f"{case}.nii.gz")[0])
    raw = list(ex.glob(f"{case}_*_.raw")) + list((DATA / "raw").glob(f"{case}_*_.raw"))
    return normalize_volume(read_raw_volume(raw[0])[0]) if raw else None


def calibration(prob: dict[str, np.ndarray], ref: dict[str, np.ndarray]) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = np.concatenate([prob[c].ravel() for c in CASES])
    y = np.concatenate([ref[c].ravel() for c in CASES])
    edges = np.linspace(0, 1, N_BINS + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, N_BINS - 1)
    n = np.bincount(idx, minlength=N_BINS)
    conf = np.bincount(idx, p, N_BINS) / np.maximum(n, 1)
    acc = np.bincount(idx, y, N_BINS) / np.maximum(n, 1)
    bins = pd.DataFrame({"tramo_inf": edges[:-1], "tramo_sup": edges[1:], "prob_media": conf, "frac_real": acc,
                         "voxeles": n, "frac_voxeles": n / n.sum()})
    fg = p > 0.05  # sin el fondo evidente, que domina el promedio
    n_fg = np.bincount(idx[fg], minlength=N_BINS)
    summ = pd.DataFrame([{
        "ece": float((n / n.sum() * np.abs(acc - conf)).sum()),
        "ece_sin_fondo": float((n_fg / n_fg.sum() * np.abs(acc - conf)).sum()),
        "tramos": N_BINS, "pacientes": len(CASES),
    }])
    return bins, summ


def tta(prob: dict[str, np.ndarray], ref: dict[str, np.ndarray]) -> pd.DataFrame:
    import segmentation_models_pytorch as smp
    import torch

    cfg = json.loads((ROOT / "app" / "model" / "config.json").read_text(encoding="utf-8"))
    folds = json.loads((CV / "folds.json").read_text(encoding="utf-8"))
    fold_of = {c: k for k, f in enumerate(folds) for c in f}
    rows = []
    for case in CASES:
        vol = load_norm(case)
        if vol is None:
            continue
        k = fold_of[case]
        model = smp.Unet(encoder_name=cfg["encoder"], encoder_weights=None, in_channels=3, classes=1,
                         decoder_channels=tuple(cfg["decoder_channels"]))
        state = torch.load(ROOT / "app" / "model" / f"fold{k}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict({kk: v.float() for kk, v in state.items()})
        p0 = predict_volume(model, vol, cfg["mode"], cfg["size"])
        p1 = predict_volume(model, vol, cfg["mode"], cfg["size"], tta_flip=True)
        rows.append({"caso": case, "fold": k, "dif_max_pred_guardada": float(np.abs(p0 - prob[case]).max()),
                     "dice": dice(postprocess(p0), ref[case]), "dice_tta": dice(postprocess(p1), ref[case])})
        print(f"TTA {case}: {rows[-1]['dice']:.4f} -> {rows[-1]['dice_tta']:.4f}", flush=True)
    df = pd.DataFrame(rows)
    if not df.empty:
        df["cambio"] = df.dice_tta - df.dice
    return df


def tta_summary(df: pd.DataFrame, n_boot: int = 10000, seed: int = 0) -> pd.DataFrame:
    """Cambio medio de Dice con TTA, IC del 95 % por bootstrap sobre pacientes y prueba de Wilcoxon pareada."""
    from scipy.stats import wilcoxon

    x = df.cambio.to_numpy(float)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = float(wilcoxon(df.dice_tta, df.dice).pvalue) if len(x) >= 6 and np.any(x != 0) else float("nan")
    return pd.DataFrame([{"pacientes": len(x), "dice": df.dice.mean(), "dice_tta": df.dice_tta.mean(),
                          "cambio_medio": x.mean(), "ci_low": lo, "ci_high": hi,
                          "mejoran": int((x > 0).sum()), "p_valor": p}])


def main() -> None:
    prob = {c: np.load(CV / f"pred_{c}.npz")["prob"].astype(np.float32) for c in CASES}
    ref = {c: np.load(DATA / "masks_ref" / f"{c}.npy") > 0 for c in CASES}
    TAB.mkdir(parents=True, exist_ok=True)
    bins, summ = calibration(prob, ref)
    bins.round(6).to_csv(TAB / "calibration_25d.csv", index=False)
    summ.round(6).to_csv(TAB / "calibration_25d_summary.csv", index=False)
    print(bins.round(3).to_string(index=False))
    print(summ.round(4).to_string(index=False))
    df = tta(prob, ref)
    df.round(6).to_csv(TAB / "tta_25d.csv", index=False)
    if not df.empty:
        summ_tta = tta_summary(df)
        summ_tta.round(6).to_csv(TAB / "tta_25d_summary.csv", index=False)
        print(summ_tta.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
