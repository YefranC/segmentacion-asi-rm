"""Inferencia autocontenida para la app: lectura de volúmenes, U-Net 2.5D y estadísticas.

No depende del paquete ``src/sij`` para que la carpeta ``app/`` pueda desplegarse sola
(p. ej. en Hugging Face Spaces).
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
RAW_NAME = re.compile(r"^(?P<kind>[A-Za-z]+)_(?P<pid>\d+)_(?P<w>\d+)_(?P<h>\d+)_(?P<n>\d+)_(?P<bpp>\d+)_\.raw$")


@dataclass
class Volume:
    data: np.ndarray                    # (z, y, x) intensidades originales
    spacing: tuple[float, float, float] | None  # (x, y, z) en mm, si se conoce
    name: str


def load_volume(path: str | Path) -> Volume:
    """Lee .raw (formato Gut 2022), .nii/.nii.gz, .npz o una imagen 2D (png/jpg/tif)."""
    path = Path(path)
    name = path.name
    low = name.lower()
    if low.endswith(".raw"):
        m = RAW_NAME.match(name)
        if not m:
            raise ValueError("El nombre del .raw debe seguir el patrón TIPO_paciente_ancho_alto_cortes_2_.raw "
                             "(p. ej. SIJ_3_400_400_18_2_.raw).")
        w, h, n, bpp = (int(m[k]) for k in ("w", "h", "n", "bpp"))
        if bpp != 2:
            raise ValueError("Solo se admiten .raw de 16 bits.")
        buf = path.read_bytes()
        if len(buf) != w * h * n * 2:
            raise ValueError(f"Tamaño inesperado ({len(buf)} bytes); se esperaban {w * h * n * 2}.")
        data = np.frombuffer(buf, dtype=">u2").reshape(n, h, w).astype(np.float32)
        return Volume(data, None, name)
    if low.endswith((".nii", ".nii.gz")):
        import nibabel as nib

        img = nib.load(str(path))
        arr = np.asarray(img.dataobj, dtype=np.float32)
        if arr.ndim == 4:
            arr = arr[..., 0]
        if arr.ndim == 2:
            arr = arr[:, :, None]
        zooms = tuple(float(s) for s in img.header.get_zooms()[:3])
        spacing = zooms if all(s > 0 for s in zooms) and zooms != (1.0, 1.0, 1.0) else None
        return Volume(arr.transpose(2, 1, 0), spacing, name)
    if low.endswith(".npz"):
        d = np.load(path)
        return Volume(d["vol"].astype(np.float32), None, name)
    if low.endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")):
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError("No se pudo leer la imagen.")
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return Volume(img.astype(np.float32)[None], None, name)
    raise ValueError("Formato no soportado. Use .raw, .nii, .nii.gz, .npz, .png o .jpg.")


def normalize(vol: np.ndarray, p_low: float = 0.5, p_high: float = 99.5) -> np.ndarray:
    lo, hi = np.percentile(vol, [p_low, p_high])
    return np.clip((vol - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


class SIJSegmenter:
    def __init__(self, model_dir: str | Path = HERE / "model"):
        import segmentation_models_pytorch as smp

        model_dir = Path(model_dir)
        self.cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.models = []
        for name in self.cfg.get("weights", ["unet_sij.pt"]):
            m = smp.Unet(encoder_name=self.cfg["encoder"], encoder_weights=None, in_channels=3, classes=1,
                         decoder_channels=tuple(self.cfg["decoder_channels"]))
            state = torch.load(model_dir / name, map_location="cpu", weights_only=True)
            m.load_state_dict({k: v.float() for k, v in state.items()})
            m.eval()
            self.models.append(m)

    def _stack(self, vol01: np.ndarray, z: int) -> np.ndarray:
        n = vol01.shape[0]
        idx = [z, z, z] if self.cfg["mode"] == "2d" else [max(z - 1, 0), z, min(z + 1, n - 1)]
        return np.stack([vol01[i] for i in idx], axis=-1)

    @torch.no_grad()
    def predict_prob(self, vol01: np.ndarray, batch: int = 8) -> np.ndarray:
        n, h, w = vol01.shape
        s = self.cfg["size"]
        xs = np.stack([cv2.resize(self._stack(vol01, z), (s, s), interpolation=cv2.INTER_AREA).transpose(2, 0, 1)
                       for z in range(n)])
        out = []
        for i in range(0, n, batch):
            x = torch.from_numpy(xs[i:i + batch]).float()
            # ensamble: promedio de las probabilidades de los modelos de cada fold
            p = torch.stack([torch.sigmoid(m(x))[:, 0] for m in self.models]).mean(0).numpy()
            out.append(p)
        p = np.concatenate(out)
        return np.stack([cv2.resize(pi, (w, h), interpolation=cv2.INTER_LINEAR) for pi in p]).astype(np.float32)

    def postprocess(self, prob: np.ndarray) -> np.ndarray:
        pp = self.cfg.get("postprocess", {"min_vox": 200, "keep": 2})
        m = prob > self.cfg.get("threshold", 0.5)
        lab, k = ndi.label(m)
        if k == 0:
            return m
        sizes = ndi.sum(m, lab, range(1, k + 1))
        order = np.argsort(sizes)[::-1][: pp["keep"]]
        min_vox = pp["min_vox"] if m.shape[0] > 1 else pp["min_vox"] // 10
        keep = [i + 1 for i in order if sizes[i] >= min_vox]
        return np.isin(lab, keep)

    def segment(self, vol: Volume) -> dict:
        t0 = time.time()
        vol01 = normalize(vol.data)
        prob = self.predict_prob(vol01)
        mask = self.postprocess(prob)
        labels = split_sides(mask)
        st = stats(labels, vol.spacing)
        st["avisos"] = check_volume(vol.data)
        st["confianza_media"] = float(prob[mask].mean()) if mask.any() else 0.0
        st["segundos"] = time.time() - t0
        return {"vol01": vol01, "prob": prob, "labels": labels, "stats": st}


def split_sides(mask: np.ndarray) -> np.ndarray:
    """Etiqueta cada componente conexa completa según el lado de la imagen donde está su centroide
    (1 = izquierda, 2 = derecha). Así una articulación que cruza la línea media (pelvis desplazada o
    rotada) no queda partida en dos colores."""
    labels = np.zeros(mask.shape, np.uint8)
    lab, k = ndi.label(mask)
    if k == 0:
        return labels
    mid = (mask.shape[2] - 1) / 2
    centroids = ndi.center_of_mass(mask, lab, range(1, k + 1))
    for i, c in enumerate(centroids, 1):
        labels[lab == i] = 1 if c[2] < mid else 2
    return labels


# Geometría de los volúmenes de entrenamiento (Gut, 2022): 18-24 cortes coronales de 400 x 400 píxeles.
TRAIN_SLICES = (18, 24)
TRAIN_SIZE = 400


def check_volume(data: np.ndarray) -> list[str]:
    """Avisos (no bloqueantes) cuando la geometría se aleja mucho de la de entrenamiento; suele indicar otra
    orientación (p. ej. un NIfTI axial) u otro protocolo, y en ese caso el resultado no es confiable."""
    n, h, w = data.shape
    out = []
    if n == 1:
        return out  # imagen 2D: no hay geometría de volumen que comparar
    if n > min(h, w):  # otra orientación: los demás avisos serían consecuencia de este
        return [f"El volumen tiene más cortes ({n}) que píxeles por lado ({h}×{w}): probablemente está en "
                "otra orientación (la red espera cortes coronales oblicuos)."]
    if not (TRAIN_SLICES[0] // 2 <= n <= TRAIN_SLICES[1] * 2):
        out.append(f"El volumen tiene {n} cortes; la red se entrenó con volúmenes de "
                   f"{TRAIN_SLICES[0]}–{TRAIN_SLICES[1]} cortes.")
    if max(h, w) / min(h, w) > 1.5:
        out.append(f"Los cortes no son aproximadamente cuadrados ({h}×{w}); la red se entrenó con cortes de "
                   f"{TRAIN_SIZE}×{TRAIN_SIZE}.")
    return out


def stats(labels: np.ndarray, spacing) -> dict:
    area_l = (labels == 1).sum(axis=(1, 2))
    area_r = (labels == 2).sum(axis=(1, 2))
    vox = int((labels > 0).sum())
    out = {
        "cortes": int(labels.shape[0]),
        "cortes_con_asi": int(((area_l + area_r) > 0).sum()),
        "voxeles_total": vox, "voxeles_izq": int(area_l.sum()), "voxeles_der": int(area_r.sum()),
        "area_izq": area_l.tolist(), "area_der": area_r.tolist(),
    }
    if spacing:
        v = float(np.prod(spacing))
        out["volumen_mm3"] = {"total": vox * v, "izq": int(area_l.sum()) * v, "der": int(area_r.sum()) * v}
    return out


# Colores de la paleta de la Fundación Santa Fe de Bogotá: azul claro (#5ac3f0) para la articulación del lado
# izquierdo de la imagen y coral (#e16e5f) para la del derecho; se distinguen bien entre sí y sobre la RM en grises.
COLOR_IZQ = (90, 195, 240)
COLOR_DER = (225, 110, 95)


def overlay(slice01: np.ndarray, lab: np.ndarray, alpha: float = 0.4, fill: bool = True) -> np.ndarray:
    """RGB uint8 con izquierda (azul claro) y derecha (coral) superpuestas."""
    base = np.clip(slice01 * 255, 0, 255).astype(np.uint8)
    rgb = np.stack([base] * 3, axis=-1).astype(np.float32)
    for v, col in ((1, COLOR_IZQ), (2, COLOR_DER)):
        m = lab == v
        if not m.any():
            continue
        c = np.array(col, np.float32)
        if fill:
            rgb[m] = (1 - alpha) * rgb[m] + alpha * c
        edge = m & ~ndi.binary_erosion(m)
        rgb[edge] = c
    return rgb.astype(np.uint8)


# Escala secuencial con la paleta FSFB y luminosidad creciente: azul oscuro (#001698) = baja probabilidad,
# aqua (#009dac) y verde (#a1d23f) intermedias, amarillo (#ffd772) = alta.
_RAMP = np.array([[0, 22, 152], [0, 157, 172], [161, 210, 63], [255, 215, 114]], np.float32)


def prob_overlay(slice01: np.ndarray, prob: np.ndarray, alpha: float = 0.6, thr: float = 0.05) -> np.ndarray:
    """RGB uint8 con la probabilidad de la red superpuesta (transparente por debajo de ``thr``)."""
    base = np.clip(slice01 * 255, 0, 255).astype(np.uint8)
    rgb = np.stack([base] * 3, axis=-1).astype(np.float32)
    p = np.clip(prob.astype(np.float32), 0, 1)
    idx = p * (len(_RAMP) - 1)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, len(_RAMP) - 1)
    f = (idx - lo)[..., None]
    col = _RAMP[lo] * (1 - f) + _RAMP[hi] * f
    a = (alpha * np.clip((p - thr) / (1 - thr), 0, 1))[..., None]
    return (rgb * (1 - a) + col * a).astype(np.uint8)


def save_mask_nifti(labels: np.ndarray, path: str | Path, spacing=None) -> Path:
    import nibabel as nib

    sp = spacing or (1.0, 1.0, 1.0)
    img = nib.Nifti1Image(np.ascontiguousarray(labels.transpose(2, 1, 0)).astype(np.uint8),
                          np.diag([sp[0], sp[1], sp[2], 1.0]))
    nib.save(img, str(path))
    return Path(path)
