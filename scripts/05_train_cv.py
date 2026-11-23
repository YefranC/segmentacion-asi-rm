"""Validación cruzada a nivel de paciente (k=3) para la U-Net 2D y 2.5D.

Cada fold: 3 pacientes de prueba; de los 6 restantes, 1 se usa como validación (early
stopping) y 5 para entrenamiento. Las particiones son idénticas para ambos modos, lo que
permite una comparación pareada por paciente.

Salidas: results/cv/<modo>/fold<k>/{best.pt, history.csv, config.json}
         results/cv/<modo>/pred_<caso>.npz   (probabilidades de prueba, float16)
         results/tables/cv_<modo>_per_case.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sij.data import load_case, predict_volume  # noqa: E402
from sij.train import TrainConfig, case_metrics, make_folds, postprocess, train_model  # noqa: E402

MASKS = ROOT / "data" / "masks_ref"
CASES = [f"SIJ_{i}" for i in range(1, 10)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="2.5d", choices=["2d", "2.5d"])
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--encoder", default="resnet18")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--tag", default=None, help="nombre de la carpeta de salida (por defecto el modo)")
    args = ap.parse_args()

    cfg = TrainConfig(mode=args.mode, epochs=args.epochs, patience=args.patience, encoder=args.encoder,
                      pretrained=not args.no_pretrained, threads=args.threads)
    tag = args.tag or args.mode.replace(".", "")
    out = ROOT / "results" / "cv" / tag
    out.mkdir(parents=True, exist_ok=True)
    folds = make_folds(CASES, args.folds, cfg.seed)
    (out / "folds.json").write_text(json.dumps(folds, indent=1), encoding="utf-8")

    rows = []
    for k, test in enumerate(folds):
        dev = [c for f in folds for c in f if c not in test]
        val = [dev[(2 * k) % len(dev)]]
        train = [c for c in dev if c not in val]
        log_f = open(out / f"fold{k}.log", "w", encoding="utf-8")

        def log(msg: str) -> None:
            print(f"[{tag} fold{k}] {msg}", flush=True)
            log_f.write(msg + "\n")
            log_f.flush()

        log(f"train={train} val={val} test={test}")
        model, hist = train_model(cfg, train, val, MASKS, out / f"fold{k}", log)
        for case in test:
            vol, _ = load_case(case)
            ref = np.load(MASKS / f"{case}.npy")
            prob = predict_volume(model, vol, cfg.mode, cfg.size)
            np.savez_compressed(out / f"pred_{case}.npz", prob=prob.astype(np.float16))
            for variant, pred in (("cruda", prob > 0.5), ("post", postprocess(prob))):
                m = case_metrics(pred, ref)
                rows.append({"modo": args.mode, "tag": tag, "fold": k, "caso": case, "variante": variant,
                             "mejor_epoca": int(hist.attrs["best_epoch"]), **m})
            log(f"test {case}: Dice={rows[-2]['dice']:.4f} (post {rows[-1]['dice']:.4f})")
        log_f.close()

    df = pd.DataFrame(rows)
    tab = ROOT / "results" / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    df.to_csv(tab / f"cv_{tag}_per_case.csv", index=False)
    summ = df.groupby("variante")[["dice", "iou", "sensibilidad", "precision", "hd95_px"]].agg(["mean", "std"])
    print(summ.round(4).to_string())


if __name__ == "__main__":
    main()
