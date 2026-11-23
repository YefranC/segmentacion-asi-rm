"""Corrección reproducible de las máscaras iniciales.

Las correcciones no se pintan a mano sobre un archivo binario: se registran como una
lista ordenada de operaciones en ``data/prompts/corrections.json``. Aplicar ese registro
a las máscaras iniciales de MedSAM reproduce exactamente las máscaras de referencia y
permite cuantificar el esfuerzo de corrección (número y tipo de operaciones, cortes
modificados, vóxeles añadidos/eliminados).

Etapas:
1. Postprocesado automático (sin intervención): por corte y articulación conserva la
   componente conexa más grande, rellena agujeros y elimina restos < ``min_px`` píxeles.
2. Correcciones manuales registradas (operaciones):
   - {"op": "clear", "z": [..], "joint": "L"|"R"|"both"}         borra (articulación no visible)
   - {"op": "reprompt", "z": [..], "joint": "L", "box": [x0,y0,x1,y1]}  nueva caja en MedSAM
   - {"op": "copy", "z": [..], "joint": "L", "src": z0}             copia la máscara de otro corte
   - {"op": "erase_poly", "z": [..], "poly": [[x,y], ...]}           borra dentro del polígono
   - {"op": "add_poly", "z": [..], "joint": "L", "poly": [[x,y], ...]} añade el polígono
   - {"op": "dilate" | "erode", "z": [..], "joint": "L", "px": n}     ajuste fino del borde
"""
from __future__ import annotations

from collections import Counter

import cv2
import numpy as np
from scipy import ndimage as ndi

JOINT_LABEL = {"L": 1, "R": 2}


def _as_list(z) -> list[int]:
    if isinstance(z, int):
        return [z]
    if isinstance(z, str) and "-" in z:
        a, b = z.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(v) for v in z]


def clean_slice(m: np.ndarray, min_px: int = 30) -> np.ndarray:
    """Componente conexa más grande + relleno de agujeros (máscara 2D binaria)."""
    if not m.any():
        return m
    lab, n = ndi.label(m)
    if n > 1:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        m = lab == (int(np.argmax(sizes)) + 1)
    m = ndi.binary_fill_holes(m)
    return m if m.sum() >= min_px else np.zeros_like(m)


def auto_clean(labels: np.ndarray, min_px: int = 30) -> np.ndarray:
    out = np.zeros_like(labels)
    for z in range(labels.shape[0]):
        for j, v in JOINT_LABEL.items():
            m = clean_slice(labels[z] == v, min_px)
            out[z][m & (out[z] == 0)] = v
    return out


def poly_mask(shape: tuple[int, int], poly: list[list[float]]) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(poly, dtype=np.float32)).astype(np.int32)], 1)
    return m.astype(bool)


def apply_ops(labels: np.ndarray, ops: list[dict], reprompt_fn=None) -> tuple[np.ndarray, Counter, set[int]]:
    """Aplica operaciones manuales. Devuelve (máscara, conteo por tipo, cortes tocados).

    reprompt_fn(z, box) -> máscara binaria 2D (necesaria solo para "reprompt").
    """
    out = labels.copy()
    counts: Counter = Counter()
    touched: set[int] = set()
    for op in ops:
        kind = op["op"]
        zs = _as_list(op["z"])
        joints = ["L", "R"] if op.get("joint", "both") == "both" else [op["joint"]]
        for z in zs:
            for j in joints:
                v = JOINT_LABEL[j]
                cur = out[z] == v
                if kind == "clear":
                    new = np.zeros_like(cur)
                elif kind == "reprompt":
                    if reprompt_fn is None:
                        raise RuntimeError("reprompt requiere el modelo MedSAM")
                    new = clean_slice(reprompt_fn(z, op["box"]))
                elif kind == "copy":
                    new = out[int(op["src"])] == v
                elif kind == "erase_poly":
                    new = cur & ~poly_mask(cur.shape, op["poly"])
                elif kind == "add_poly":
                    new = cur | poly_mask(cur.shape, op["poly"])
                elif kind == "dilate":
                    new = ndi.binary_dilation(cur, iterations=int(op["px"]))
                elif kind == "erode":
                    new = ndi.binary_erosion(cur, iterations=int(op["px"]))
                else:
                    raise ValueError(f"operación desconocida: {kind}")
                out[z][cur] = 0
                out[z][new & (out[z] == 0)] = v
            touched.add(z)
        counts[kind] += len(zs) * (len(joints) if kind != "erase_poly" else 1)
    return out, counts, touched
