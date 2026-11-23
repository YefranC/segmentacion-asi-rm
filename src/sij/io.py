"""Lectura de los volúmenes .raw del dataset de Gut (2022) y utilidades de E/S.

Formato publicado: 16 bits por píxel, big-endian, sin cabecera. El nombre del
archivo codifica la geometría: ``TIPO_paciente_ancho_alto_cortes_bytesPorPixel_.raw``
(p. ej. ``SIJ_1_400_400_18_2_.raw``). El dataset no publica el espaciado de vóxel,
por lo que las medidas de tamaño se reportan en vóxeles/píxeles.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RAW_NAME = re.compile(
    r"^(?P<kind>[A-Za-z]+)_(?P<pid>\d+)_(?P<width>\d+)_(?P<height>\d+)_(?P<slices>\d+)_(?P<bpp>\d+)_\.raw$"
)


@dataclass(frozen=True)
class RawInfo:
    kind: str
    pid: int
    width: int
    height: int
    slices: int
    bytes_per_pixel: int

    @property
    def case_id(self) -> str:
        return f"{self.kind.upper()}_{self.pid}"

    @property
    def n_bytes(self) -> int:
        return self.width * self.height * self.slices * self.bytes_per_pixel


def parse_raw_name(name: str) -> RawInfo:
    m = RAW_NAME.match(Path(name).name)
    if not m:
        raise ValueError(
            f"Nombre no reconocido: {name!r}. Se espera TIPO_paciente_ancho_alto_cortes_bpp_.raw"
        )
    g = m.groupdict()
    return RawInfo(g["kind"], int(g["pid"]), int(g["width"]), int(g["height"]),
                   int(g["slices"]), int(g["bpp"]))


def read_raw_bytes(buf: bytes, info: RawInfo) -> np.ndarray:
    """Convierte el contenido de un .raw en un arreglo (cortes, alto, ancho) uint16."""
    if info.bytes_per_pixel != 2:
        raise ValueError("Solo se soportan volúmenes de 16 bits (2 bytes por píxel).")
    if len(buf) != info.n_bytes:
        raise ValueError(f"Tamaño inesperado: {len(buf)} bytes, se esperaban {info.n_bytes}.")
    vol = np.frombuffer(buf, dtype=">u2").reshape(info.slices, info.height, info.width)
    return vol.astype(np.uint16)


def read_raw_volume(path: str | Path) -> tuple[np.ndarray, RawInfo]:
    path = Path(path)
    info = parse_raw_name(path.name)
    return read_raw_bytes(path.read_bytes(), info), info


def normalize_volume(vol: np.ndarray, p_low: float = 0.5, p_high: float = 99.5) -> np.ndarray:
    """Recorte por percentiles (calculados en todo el volumen) y escalado a [0, 1] float32."""
    v = vol.astype(np.float32)
    lo, hi = np.percentile(v, [p_low, p_high])
    v = np.clip((v - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return v.astype(np.float32)


def to_uint8(slice01: np.ndarray) -> np.ndarray:
    return np.clip(slice01 * 255.0 + 0.5, 0, 255).astype(np.uint8)


# --- NIfTI (para visores como ITK-SNAP / 3D Slicer y para la app) -----------------

def save_nifti(arr_zyx: np.ndarray, path: str | Path, spacing=(1.0, 1.0, 1.0)) -> None:
    """Guarda un arreglo (z, y, x) como NIfTI (x, y, z). Espaciado desconocido -> 1 mm."""
    import nibabel as nib

    affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
    img = nib.Nifti1Image(np.ascontiguousarray(arr_zyx.transpose(2, 1, 0)), affine)
    nib.save(img, str(path))


def load_nifti(path: str | Path) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Carga un NIfTI y devuelve (arreglo z,y,x; espaciado x,y,z)."""
    import nibabel as nib

    img = nib.load(str(path))
    data = np.asarray(img.dataobj)
    if data.ndim == 2:
        data = data[:, :, None]
    if data.ndim == 4:
        data = data[..., 0]
    spacing = tuple(float(s) for s in img.header.get_zooms()[:3])
    return data.transpose(2, 1, 0), spacing  # type: ignore[return-value]
