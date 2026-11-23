"""Montajes y superposiciones para inspección visual y para las figuras del artículo."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Sequence

import matplotlib

# En scripts se usa un backend sin ventana; en Jupyter se respeta el backend inline.
if "ipykernel" not in sys.modules and not os.environ.get("MPLBACKEND"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Colores consistentes: referencia (verde), predicción/inicial (magenta), cajas (amarillo)
C_REF = "#22c55e"
C_PRED = "#e11d48"
C_ALT = "#3b82f6"
C_BOX = "#facc15"


def montage(
    vol01: np.ndarray,
    slices: Sequence[int] | None = None,
    masks: dict[str, np.ndarray] | None = None,
    boxes: dict[int, list[Sequence[float]]] | None = None,
    crop: tuple[int, int, int, int] | None = None,
    ncols: int = 6,
    panel_in: float = 2.6,
    grid_step: int | None = None,
    title: str | None = None,
    out: str | Path | None = None,
    dpi: int = 110,
):
    """Dibuja un montaje de cortes.

    masks: {etiqueta: volumen binario (z,y,x)} dibujados como contornos.
    boxes: {z: [[x0,y0,x1,y1], ...]} cajas de prompt.
    crop:  (x0, y0, x1, y1) recorte común para todos los paneles.
    grid_step: si se da, dibuja una rejilla con coordenadas (útil para ubicar cajas).
    """
    colors = [C_PRED, C_REF, C_ALT, "#f97316"]
    slices = list(range(vol01.shape[0])) if slices is None else list(slices)
    nrows = int(np.ceil(len(slices) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * panel_in, nrows * panel_in), squeeze=False)
    x0, y0, x1, y1 = crop if crop else (0, 0, vol01.shape[2], vol01.shape[1])
    for ax in axes.ravel():
        ax.axis("off")
    for ax, z in zip(axes.ravel(), slices):
        ax.imshow(vol01[z, y0:y1, x0:x1], cmap="gray", vmin=0, vmax=1,
                  extent=(x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5))
        if masks:
            for (label, m), c in zip(masks.items(), colors):
                if m[z].any():
                    ax.contour(np.arange(x0, x1), np.arange(y0, y1), m[z, y0:y1, x0:x1].astype(float),
                               levels=[0.5], colors=[c], linewidths=1.0)
        if boxes and z in boxes:
            for b in boxes[z]:
                ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1],
                                           fill=False, ec=C_BOX, lw=1.0, ls="--"))
        if grid_step:
            ax.axis("on")
            ticks_x = np.arange((x0 // grid_step) * grid_step, x1, grid_step)
            ticks_y = np.arange((y0 // grid_step) * grid_step, y1, grid_step)
            ax.set_xticks(ticks_x)
            ax.set_yticks(ticks_y)
            ax.tick_params(labelsize=6, length=2)
            ax.grid(color="cyan", alpha=0.35, lw=0.5)
        ax.set_title(f"z={z}", fontsize=8, pad=2)
    if masks:
        handles = [plt.Line2D([], [], color=c, lw=1.5, label=l) for l, c in zip(masks.keys(), colors)]
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8, frameon=False)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0.03 if masks else 0, 1, 0.97 if title else 1))
    if out:
        fig.savefig(out, dpi=dpi)
        plt.close(fig)
    return fig


def joint_sheet(
    vol01: np.ndarray,
    slices: Sequence[int],
    crops: dict[str, tuple[int, int, int, int]],
    masks: dict[str, np.ndarray] | None = None,
    boxes: dict[int, dict[str, Sequence[float]]] | None = None,
    grid_step: int = 10,
    panel_w_in: float = 2.0,
    title: str | None = None,
    out: str | Path | None = None,
    dpi: int = 100,
    ncols: int | None = None,
):
    """Hoja de revisión con un recorte ampliado por articulación (L y R) para cada corte.

    crops: {"L": (x0,y0,x1,y1), "R": (x0,y0,x1,y1)} en coordenadas de la imagen completa.
    """
    colors = [C_PRED, C_REF, C_ALT, "#f97316"]
    panels = [(z, j) for z in slices for j in crops]
    ncols = ncols or len(panels)
    nrows = int(np.ceil(len(panels) / ncols))
    cw = max(c[2] - c[0] for c in crops.values())
    ch = max(c[3] - c[1] for c in crops.values())
    panel_h_in = panel_w_in * ch / cw
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * panel_w_in, nrows * (panel_h_in + 0.3) + 0.3),
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (z, j) in zip(axes.ravel(), panels):
        ax.axis("on")
        x0, y0, x1, y1 = crops[j]
        ax.imshow(vol01[z, y0:y1, x0:x1], cmap="gray", vmin=0, vmax=1,
                  extent=(x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5))
        if masks:
            for (label, m), c in zip(masks.items(), colors):
                if m[z, y0:y1, x0:x1].any():
                    ax.contour(np.arange(x0, x1), np.arange(y0, y1), m[z, y0:y1, x0:x1].astype(float),
                               levels=[0.5], colors=[c], linewidths=0.9)
        if boxes and z in boxes and j in boxes[z]:
            b = boxes[z][j]
            ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1],
                                       fill=False, ec=C_BOX, lw=0.9, ls="--"))
        ax.set_xticks(np.arange((x0 // grid_step + 1) * grid_step, x1, grid_step))
        ax.set_yticks(np.arange((y0 // grid_step + 1) * grid_step, y1, grid_step))
        ax.tick_params(labelsize=5, length=1.5, pad=1)
        for lab in ax.get_xticklabels()[1::2]:
            lab.set_visible(False)
        ax.grid(color="cyan", alpha=0.3, lw=0.4)
        ax.set_title(f"z={z} {j}", fontsize=7, pad=2)
    if masks:
        handles = [plt.Line2D([], [], color=c, lw=1.5, label=l) for l, c in zip(masks.keys(), colors)]
        fig.legend(handles=handles, loc="upper right", ncol=len(handles), fontsize=7, frameon=False)
    if title:
        fig.suptitle(title, fontsize=9, x=0.01, ha="left")
    fig.tight_layout(pad=0.4)
    if out:
        fig.savefig(out, dpi=dpi)
        plt.close(fig)
    return fig


def overlay_rgb(slice01: np.ndarray, mask: np.ndarray | None, color=(225, 29, 72), alpha: float = 0.45,
                contour: bool = True) -> np.ndarray:
    """Imagen RGB uint8 con la máscara superpuesta (para la app y figuras rápidas)."""
    base = np.clip(slice01 * 255, 0, 255).astype(np.uint8)
    rgb = np.stack([base] * 3, axis=-1).astype(np.float32)
    if mask is not None and mask.any():
        m = mask.astype(bool)
        col = np.array(color, dtype=np.float32)
        rgb[m] = (1 - alpha) * rgb[m] + alpha * col
        if contour:
            from scipy import ndimage as ndi

            edge = m & ~ndi.binary_erosion(m, iterations=1)
            rgb[edge] = col
    return rgb.astype(np.uint8)
