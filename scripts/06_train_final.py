"""Prepara el modelo de despliegue (app/model/).

Estrategia por defecto: **ensamble de los modelos de la validación cruzada** (como hace
nnU-Net). Cada modelo de fold fue seleccionado por su Dice de validación (parada temprana),
así que el ensamble no depende de entrenar a ciegas un número fijo de épocas. Durante la
validación cruzada se observaron caídas bruscas y transitorias del Dice de validación entre
épocas; un modelo final entrenado sin paciente de validación podría quedar en uno de esos
estados sin que se note. En el ensamble, las probabilidades de los 3 modelos se promedian.

Alternativa (--strategy full): entrenar con los 9 pacientes durante la mediana de las
mejores épocas de la validación cruzada.

Salidas: app/model/fold*.pt (pesos float16) y app/model/config.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sij.train import TrainConfig, train_model  # noqa: E402

CASES = [f"SIJ_{i}" for i in range(1, 10)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="2.5d", choices=["2d", "2.5d"])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--strategy", default="ensemble", choices=["ensemble", "full"])
    ap.add_argument("--epochs", type=int, default=None, help="solo para --strategy full")
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()

    tag = args.tag or args.mode.replace(".", "")
    cv = pd.read_csv(ROOT / "results" / "tables" / f"cv_{tag}_per_case.csv")
    cfg = TrainConfig(mode=args.mode, threads=args.threads)
    app_model = ROOT / "app" / "model"
    app_model.mkdir(parents=True, exist_ok=True)
    for old in app_model.glob("*.pt"):
        old.unlink()

    if args.strategy == "ensemble":
        weights = []
        for fold_dir in sorted((ROOT / "results" / "cv" / tag).glob("fold*")):
            if not (fold_dir / "best.pt").exists():
                continue
            state = torch.load(fold_dir / "best.pt", map_location="cpu", weights_only=True)
            name = f"{fold_dir.name}.pt"
            torch.save({k: v.half() for k, v in state.items()}, app_model / name)
            weights.append(name)
        epochs = None
        train_info = "ensamble de los modelos de validación cruzada (cada uno con parada temprana)"
    else:
        epochs = args.epochs or int(cv.groupby("fold")["mejor_epoca"].first().median())
        cfg.epochs = epochs
        out = ROOT / "results" / "final" / tag
        print(f"Entrenando modelo final {args.mode} con {len(CASES)} pacientes durante {epochs} épocas")
        model, _ = train_model(cfg, CASES, [], ROOT / "data" / "masks_ref", out,
                               log=lambda m: print(f"[final {tag}] {m}", flush=True))
        torch.save({k: v.half() for k, v in model.state_dict().items()}, app_model / "full.pt")
        weights = ["full.pt"]
        train_info = f"9 pacientes, {epochs} épocas"

    post = cv[cv.variante == "post"]
    meta = {
        "mode": args.mode, "encoder": cfg.encoder, "size": cfg.size,
        "decoder_channels": list(cfg.decoder_channels), "threshold": 0.5,
        "postprocess": {"min_vox": 200, "keep": 2}, "weights": weights, "strategy": args.strategy,
        "epochs": epochs, "best_epochs_cv": [int(v) for v in cv.groupby("fold")["mejor_epoca"].first()],
        "train_info": train_info, "cv_dice_mean": float(post["dice"].mean()),
        "cv_dice_std": float(post["dice"].std()),
    }
    (app_model / "config.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
