"""Construye las máscaras de referencia a partir de las máscaras iniciales de MedSAM:
postprocesado automático + correcciones manuales registradas en
data/prompts/corrections.json. Cuantifica el esfuerzo de corrección y el acuerdo de las
máscaras iniciales (SAM y MedSAM) con la referencia final.

Salidas:
    data/masks_ref/SIJ_k.npy                      uint8: 0 fondo, 1 ASI izq. (imagen), 2 der.
    data/nifti/SIJ_k_ref.nii.gz                   máscara en NIfTI (para visores)
    results/tables/annotation_effort.csv          esfuerzo de corrección por caso
    results/tables/annotation_agreement.csv       Dice/HD95 inicial vs. referencia
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sij.correct import apply_ops, auto_clean  # noqa: E402
from sij.io import save_nifti  # noqa: E402
from sij.metrics import all_metrics  # noqa: E402
from sij.prompts import load_prompts, n_interactions  # noqa: E402

DATA = ROOT / "data"
TAB = ROOT / "results" / "tables"


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=None, help="solo estos casos (no reescribe las tablas)")
    args = ap.parse_args()

    prompts = load_prompts(DATA / "prompts" / "prompts.json")
    corr_file = DATA / "prompts" / "corrections.json"
    corrections = json.loads(corr_file.read_text(encoding="utf-8")) if corr_file.exists() else {}
    cases = sorted((k for k in prompts if k.startswith("SIJ_")), key=lambda c: int(c.split("_")[1]))
    if args.cases:
        cases = [c for c in cases if c in args.cases]
    (DATA / "masks_ref").mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    seg = None  # MedSAM se carga solo si hay operaciones "reprompt"

    effort, agree = [], []
    for case in cases:
        vol01 = np.load(DATA / "volumes" / f"{case}.npz")["norm"].astype(np.float32)
        init = np.load(DATA / "masks_medsam" / f"{case}.npy")
        auto = auto_clean(init)
        ops = corrections.get(case, {}).get("ops", [])

        def reprompt(z, box):
            nonlocal seg
            if seg is None:
                from sij.samseg import PromptSegmenter
                seg = PromptSegmenter("medsam", threads=12)
            se = seg.embed_cached(vol01, case, z, DATA / "cache" / "emb_medsam")
            return seg.predict(se, [box])[0] > 0.5

        ref, counts, touched = apply_ops(auto, ops, reprompt)
        np.save(DATA / "masks_ref" / f"{case}.npy", ref)
        save_nifti(ref, DATA / "nifti" / f"{case}_ref.nii.gz")

        a, r = auto > 0, ref > 0
        slices_ref = int(r.any(axis=(1, 2)).sum())
        effort.append({
            "caso": case,
            "cortes": int(vol01.shape[0]),
            "cortes_con_ASI": slices_ref,
            "cajas_prompt": n_interactions(prompts[case]),
            "ops_manuales": int(sum(counts.values())),
            **{f"op_{k}": int(v) for k, v in sorted(counts.items())},
            "cortes_corregidos": len(touched),
            "frac_cortes_corregidos": round(len(touched) / max(slices_ref, 1), 3),
            "vox_auto": int(a.sum()),
            "vox_ref": int(r.sum()),
            "vox_anadidos": int((r & ~a).sum()),
            "vox_eliminados": int((a & ~r).sum()),
        })
        for name in ("medsam", "sam"):
            f = DATA / f"masks_{name}" / f"{case}.npy"
            if not f.exists():
                continue
            m0 = np.load(f)
            for stage, m in (("inicial", m0 > 0), ("auto", auto_clean(m0) > 0)):
                agree.append({"caso": case, "modelo": name, "etapa": stage, **all_metrics(m, r)})
        print(f"{case}: {int(sum(counts.values()))} ops manuales, {len(touched)} cortes corregidos")

    eff = pd.DataFrame(effort).fillna(0)
    ag = pd.DataFrame(agree)
    if not args.cases:
        eff.to_csv(TAB / "annotation_effort.csv", index=False)
        ag.to_csv(TAB / "annotation_agreement.csv", index=False)
    print(eff.to_string(index=False))
    if not ag.empty:
        summ = ag.groupby(["modelo", "etapa"])[["dice", "iou", "sensibilidad", "precision", "hd95_px"]] \
            .agg(["mean", "std"]).round(3)
        print(summ.to_string())


if __name__ == "__main__":
    main()
