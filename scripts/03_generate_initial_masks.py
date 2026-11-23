"""Genera máscaras iniciales de la articulación sacroilíaca con SAM y MedSAM a partir de
las cajas de data/prompts/prompts.json (interpoladas entre cortes clave).

Salidas por modelo (sam | medsam):
    data/masks_<modelo>/SIJ_k.npy     uint8 (z, y, x): 0 fondo, 1 = ASI izquierda (imagen), 2 = derecha
    data/masks_<modelo>/SIJ_k_prob.npz probabilidades float16 por articulación (para re-umbralizar)
    data/cache/emb_<modelo>/SIJ_k_zNN.pt embeddings de imagen (para re-prompting rápido)
    results/tables/initial_masks_timing.csv

Uso:
    python scripts/03_generate_initial_masks.py                 # ambos modelos, 9 casos
    python scripts/03_generate_initial_masks.py --models medsam --cases SIJ_3
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sij.prompts import JOINTS, boxes_for_case, load_prompts  # noqa: E402
from sij.samseg import PromptSegmenter, SliceEmbedding  # noqa: E402

PROMPTS = ROOT / "data" / "prompts" / "prompts.json"


def load_or_embed(seg: PromptSegmenter, vol01: np.ndarray, case: str, z: int, cache_dir: Path) -> SliceEmbedding:
    f = cache_dir / f"{case}_z{z:02d}.pt"
    if f.exists():
        d = torch.load(f, weights_only=True)
        return SliceEmbedding(d["emb"].float(), d["orig"], d["resh"], seg.to_rgb(vol01[z]))
    se = seg.embed(vol01[z])
    torch.save({"emb": se.emb.half(), "orig": se.original_size, "resh": se.reshaped_size}, f)
    return se


def run_model(name: str, cases: list[str], prompts: dict, threads: int) -> list[dict]:
    seg = PromptSegmenter(name, threads=threads)
    out_dir = ROOT / "data" / f"masks_{name}"
    cache_dir = ROOT / "data" / "cache" / f"emb_{name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in cases:
        vol01 = np.load(ROOT / "data" / "volumes" / f"{case}.npz")["norm"].astype(np.float32)
        boxes = boxes_for_case(prompts[case])
        labels = np.zeros(vol01.shape, np.uint8)
        probs = {j: np.zeros(vol01.shape, np.float16) for j in JOINTS}
        t0 = time.time()
        for z in sorted(boxes):
            se = load_or_embed(seg, vol01, case, z, cache_dir)
            js = [j for j in JOINTS if j in boxes[z]]
            p = seg.predict(se, [boxes[z][j] for j in js])
            for k, j in enumerate(js):
                probs[j][z] = p[k].astype(np.float16)
            # asignación por máxima probabilidad donde se superponen
            stack = np.stack([probs[j][z].astype(np.float32) for j in JOINTS])
            fg = stack.max(0) > 0.5
            labels[z][fg] = (stack.argmax(0)[fg] + 1).astype(np.uint8)
        dt = time.time() - t0
        np.save(out_dir / f"{case}.npy", labels)
        np.savez_compressed(out_dir / f"{case}_prob.npz", **probs)
        rows.append({"modelo": name, "caso": case, "cortes_con_prompt": len(boxes),
                     "segundos": round(dt, 1), "seg_por_corte": round(dt / max(len(boxes), 1), 2),
                     "voxeles": int((labels > 0).sum())})
        print(f"[{name}] {case}: {len(boxes)} cortes, {dt:.0f}s, {int((labels > 0).sum())} vóxeles", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["medsam", "sam"])
    ap.add_argument("--cases", nargs="+", default=None)
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()

    prompts = load_prompts(PROMPTS)
    cases = args.cases or sorted((k for k in prompts if k.startswith("SIJ_")), key=lambda c: int(c.split("_")[1]))
    rows = []
    for m in args.models:
        rows += run_model(m, cases, prompts, args.threads)
    tab = ROOT / "results" / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    f = tab / "initial_masks_timing.csv"
    df = pd.DataFrame(rows)
    if f.exists():
        old = pd.read_csv(f)
        old = old[~old.set_index(["modelo", "caso"]).index.isin(df.set_index(["modelo", "caso"]).index)]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(f, index=False)


if __name__ == "__main__":
    main()
