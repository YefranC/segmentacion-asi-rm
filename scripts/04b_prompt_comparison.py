"""Compara tipos de indicación (prompt) para SAM y MedSAM: caja delimitadora frente a un clic.

Para cada articulación y corte con caja, donde la referencia contiene esa articulación, se segmenta con:
  - caja:          la misma caja interpolada que generó las máscaras iniciales
  - clic central:  un punto en el centro de esa caja (misma información de ubicación, un solo clic)
  - clic ideal:    el punto de la referencia más alejado de su borde; simula a un anotador que hace clic
                   justo en el centro de la estructura (usa la referencia, por lo que es una cota optimista)
Con un clic se evalúan los dos modos de salida del decodificador: "multi" (3 candidatas y se elige la de
mayor IoU predicho, uso estándar de SAM) y "single" (salida única, modo con el que se ajustó MedSAM); para
cada modelo se reporta su modo más favorable, lo que hace conservadora la comparación caja frente a clic.
Se calcula el Dice contra la referencia corregida por articulación y corte, se promedia por paciente y
se reporta la media ± DE entre los 9 pacientes. Usa los embeddings guardados por el script 03.

Advertencia: la referencia se construyó corrigiendo las máscaras de MedSAM con caja, lo que favorece a esa
combinación; la comparación caja frente a clic dentro de SAM no tiene ese sesgo de origen.

Salidas: results/tables/prompt_comparison.csv (por articulación y corte)
         results/tables/prompt_comparison_summary.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sij.correct import JOINT_LABEL, clean_slice  # noqa: E402
from sij.metrics import dice  # noqa: E402
from sij.prompts import boxes_for_case, load_prompts  # noqa: E402
from sij.samseg import PromptSegmenter  # noqa: E402

DATA, TAB = ROOT / "data", ROOT / "results" / "tables"
PROMPT_NAMES = {"box": "caja", "center": "clic central", "ideal": "clic ideal"}


def ideal_point(mask: np.ndarray) -> list[float]:
    dt = ndi.distance_transform_edt(mask)
    y, x = np.unravel_index(int(np.argmax(dt)), dt.shape)
    return [float(x), float(y)]


def main() -> None:
    prompts = load_prompts(DATA / "prompts" / "prompts.json")
    cases = sorted((k for k in prompts if k.startswith("SIJ_")), key=lambda c: int(c.split("_")[1]))
    rows = []
    for name in ("sam", "medsam"):
        seg = PromptSegmenter(name, threads=6)
        cache = DATA / "cache" / f"emb_{name}"
        for case in cases:
            vol01 = np.load(DATA / "volumes" / f"{case}.npz")["norm"].astype(np.float32)
            ref = np.load(DATA / "masks_ref" / f"{case}.npy")
            boxes = boxes_for_case(prompts[case])
            for z in sorted(boxes):
                js = [j for j in ("L", "R") if j in boxes[z] and (ref[z] == JOINT_LABEL[j]).any()]
                if not js:
                    continue
                se = seg.embed_cached(vol01, case, z, cache)
                bxs = [boxes[z][j] for j in js]
                centers = [[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] for b in bxs]
                ideals = [ideal_point(ref[z] == JOINT_LABEL[j]) for j in js]
                preds = {"box": seg.predict(se, bxs)}
                for mode, mm in (("multi", True), ("single", False)):  # se evalúan ambos modos de salida
                    preds[f"center_{mode}"] = seg.predict_points(se, centers, multimask=mm)
                    preds[f"ideal_{mode}"] = seg.predict_points(se, ideals, multimask=mm)
                for k, j in enumerate(js):
                    r = ref[z] == JOINT_LABEL[j]
                    for ptype, p in preds.items():
                        m = p[k] > 0.5
                        rows.append({"modelo": name, "caso": case, "z": z, "articulacion": j, "prompt": ptype,
                                     "dice": dice(m, r), "dice_post": dice(clean_slice(m), r)})
            print(f"[{name}] {case} listo", flush=True)
    df = pd.DataFrame(rows)
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / "prompt_comparison.csv", index=False)
    per_case = df.groupby(["modelo", "prompt", "caso"])[["dice", "dice_post"]].mean().reset_index()
    summ = per_case.groupby(["modelo", "prompt"])[["dice", "dice_post"]].agg(["mean", "std"]).round(3)
    summ.to_csv(TAB / "prompt_comparison_summary.csv")
    print(f"articulación-cortes evaluados por modelo: {len(df) // (2 * df.prompt.nunique())}")
    print(summ.to_string())


if __name__ == "__main__":
    main()
