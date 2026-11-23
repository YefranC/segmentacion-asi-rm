"""Cajas delimitadoras (prompts) por corte.

El anotador define cajas solo en algunos *cortes clave* para cada articulación y un
rango de cortes donde la articulación es visible; las cajas de los cortes intermedios
se obtienen por interpolación lineal de sus coordenadas. Esto reduce el número de
interacciones necesarias para anotar un volumen completo.

Formato (data/prompts/prompts.json):
{
  "SIJ_3": {
    "L": {"z_range": [5, 13], "key": {"6": [x0, y0, x1, y1], "9": [...], "12": [...]}},
    "R": {...}
  }
}
"L" y "R" se refieren al lado izquierdo/derecho *de la imagen* (el dataset no publica
la orientación anatómica).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

JOINTS = ("L", "R")


def load_prompts(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_prompts(prompts: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(prompts, indent=1), encoding="utf-8")


def interpolate_boxes(joint_spec: dict) -> dict[int, list[float]]:
    """Devuelve {z: [x0,y0,x1,y1]} para todos los cortes del rango de la articulación."""
    if not joint_spec:
        return {}
    z0, z1 = joint_spec["z_range"]
    keys = sorted((int(z), np.asarray(b, dtype=float)) for z, b in joint_spec["key"].items())
    zs = np.array([k[0] for k in keys])
    bs = np.stack([k[1] for k in keys])
    out = {}
    for z in range(z0, z1 + 1):
        box = np.array([np.interp(z, zs, bs[:, i]) for i in range(4)])
        out[z] = [float(round(v, 1)) for v in box]
    return out


def boxes_for_case(case_spec: dict) -> dict[int, dict[str, list[float]]]:
    """{z: {"L": box, "R": box}} combinando ambas articulaciones."""
    out: dict[int, dict[str, list[float]]] = {}
    for j in JOINTS:
        for z, b in interpolate_boxes(case_spec.get(j, {})).items():
            out.setdefault(z, {})[j] = b
    return out


def n_interactions(case_spec: dict) -> int:
    """Número de cajas dibujadas por el anotador (interacciones de prompt)."""
    return sum(len(case_spec.get(j, {}).get("key", {})) for j in JOINTS)
