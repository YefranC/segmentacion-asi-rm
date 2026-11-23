"""Hojas de revisión visual: montajes recortados de la región sacroilíaca con rejilla de
coordenadas y, opcionalmente, cajas y máscaras superpuestas.

Uso:
    python scripts/tools/render_review.py SIJ_3 --out review/SIJ_3.png
    python scripts/tools/render_review.py SIJ_3 --masks medsam ref --boxes --slices 4-14
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sij.prompts import boxes_for_case, load_prompts  # noqa: E402
from sij.viz import joint_sheet, montage  # noqa: E402

MASK_DIRS = {
    "sam": ROOT / "data" / "masks_sam",
    "medsam": ROOT / "data" / "masks_medsam",
    "ref": ROOT / "data" / "masks_ref",
}


def parse_slices(s: str | None, n: int) -> list[int]:
    if not s:
        return list(range(n))
    out: list[int] = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return [z for z in out if 0 <= z < n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--out", required=True)
    ap.add_argument("--slices", default=None)
    ap.add_argument("--crop", default="40,100,360,340", help="x0,y0,x1,y1")
    ap.add_argument("--masks", nargs="*", default=[], help="sam medsam ref")
    ap.add_argument("--boxes", action="store_true")
    ap.add_argument("--ncols", type=int, default=6)
    ap.add_argument("--panel", type=float, default=3.0)
    ap.add_argument("--grid", type=int, default=40)
    ap.add_argument("--dpi", type=int, default=90)
    ap.add_argument("--joints", default=None,
                    help="hoja por articulación: 'xL0,yL0,xL1,yL1;xR0,yR0,xR1,yR1'")
    args = ap.parse_args()

    vol = np.load(ROOT / "data" / "volumes" / f"{args.case}.npz")["norm"].astype(np.float32)
    slices = parse_slices(args.slices, vol.shape[0])
    masks = {}
    for name in args.masks:
        f = MASK_DIRS[name] / f"{args.case}.npy"
        if f.exists():
            masks[name] = np.load(f) > 0
    boxes_by_joint = None
    if args.boxes:
        spec = load_prompts(ROOT / "data" / "prompts" / "prompts.json").get(args.case, {})
        boxes_by_joint = boxes_for_case(spec)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if args.joints:
        cl, cr = (tuple(int(v) for v in part.split(",")) for part in args.joints.split(";"))
        joint_sheet(vol, slices, {"L": cl, "R": cr}, masks=masks or None, boxes=boxes_by_joint,
                    grid_step=args.grid, panel_w_in=args.panel, title=args.case, out=args.out,
                    dpi=args.dpi, ncols=args.ncols)
        print(args.out)
        return
    boxes = {z: list(d.values()) for z, d in boxes_by_joint.items()} if boxes_by_joint else None
    crop = tuple(int(v) for v in args.crop.split(","))
    montage(vol, slices=slices, masks=masks or None, boxes=boxes, crop=crop, ncols=args.ncols,
            panel_in=args.panel, grid_step=args.grid or None, title=args.case, out=args.out, dpi=args.dpi)
    print(args.out)


if __name__ == "__main__":
    main()
