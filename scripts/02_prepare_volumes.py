"""Prepara los volúmenes SIJ: lectura .raw -> arreglos normalizados, NIfTI, montajes y
estadísticas descriptivas (análisis exploratorio para el artículo).

Salidas:
    data/volumes/SIJ_k.npz        vol (uint16 original), norm (float16 en [0,1])
    data/nifti/SIJ_k.nii.gz       volumen original para visores (ITK-SNAP, 3D Slicer)
    results/figures/eda/*.png     montajes por volumen y figura resumen
    results/tables/eda_volumes.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sij.io import normalize_volume, read_raw_volume, save_nifti  # noqa: E402
from sij.viz import montage  # noqa: E402

RAW = ROOT / "data" / "raw"
VOL = ROOT / "data" / "volumes"
NII = ROOT / "data" / "nifti"
FIG = ROOT / "results" / "figures" / "eda"
TAB = ROOT / "results" / "tables"


def main() -> None:
    for d in (VOL, NII, FIG, TAB):
        d.mkdir(parents=True, exist_ok=True)
    rows = []
    raws = sorted(RAW.glob("SIJ_*_.raw"), key=lambda p: int(p.name.split("_")[1]))
    for path in raws:
        vol, info = read_raw_volume(path)
        norm = normalize_volume(vol)
        np.savez_compressed(VOL / f"{info.case_id}.npz", vol=vol, norm=norm.astype(np.float16))
        save_nifti(vol, NII / f"{info.case_id}.nii.gz")
        montage(norm, ncols=6, title=f"{info.case_id} - {info.slices} cortes de {info.height}x{info.width}",
                out=FIG / f"{info.case_id}_montage.png", panel_in=2.2, dpi=90)
        nz = vol[vol > 0]
        rows.append({
            "caso": info.case_id, "cortes": info.slices, "alto": info.height, "ancho": info.width,
            "min": int(vol.min()), "max": int(vol.max()), "media": float(vol.mean()),
            "p1": float(np.percentile(vol, 1)), "p50": float(np.percentile(vol, 50)),
            "p99": float(np.percentile(vol, 99)), "frac_ceros": float((vol == 0).mean()),
            "media_no_cero": float(nz.mean()) if nz.size else 0.0,
        })
        print(f"{info.case_id}: {vol.shape} rango=[{vol.min()}, {vol.max()}]")
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "eda_volumes.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
