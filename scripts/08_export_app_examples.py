"""Copia casos de ejemplo del dataset (CC BY 4.0) a app/examples/ en dos formatos:
NIfTI (.nii.gz) y el .raw original, para mostrar ambos caminos de lectura en la app."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sij.io import read_raw_volume, save_nifti  # noqa: E402

EX = ROOT / "app" / "examples"


def main() -> None:
    EX.mkdir(parents=True, exist_ok=True)
    for case in ("SIJ_3", "SIJ_6"):
        raw = next((ROOT / "data" / "raw").glob(f"{case}_*_.raw"))
        vol, _ = read_raw_volume(raw)
        save_nifti(vol, EX / f"{case}.nii.gz")
    raw9 = next((ROOT / "data" / "raw").glob("SIJ_9_*_.raw"))
    shutil.copy(raw9, EX / raw9.name)
    for f in sorted(EX.iterdir()):
        print(f"{f.name}: {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
