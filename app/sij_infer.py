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


FORMATS_MSG = ("Formatos admitidos: volumen NIfTI (.nii o .nii.gz), volumen .raw del conjunto público de Gut "
               "o una imagen de un corte (.png, .jpg).")
MAX_VOXELS = 80_000_000   # ~300 cortes de 512 x 512: más que eso no es una RM de sacroilíacas y agotaría la memoria
MIN_SIDE = 64


def load_volume(path: str | Path) -> Volume:
    """Lee .raw (formato Gut 2022), .nii/.nii.gz, .npz o una imagen 2D (png/jpg/tif) y la valida.

    Los errores se devuelven como ValueError con un mensaje pensado para el usuario final."""
    path = Path(path)
    name = path.name
    low = name.lower()
    if low.endswith(".raw"):
        m = RAW_NAME.match(name)
        if not m:
            raise ValueError("No se puede interpretar el archivo .raw: su nombre debe indicar el tamaño, con el "
                             "patrón TIPO_paciente_ancho_alto_cortes_2_.raw (por ejemplo SIJ_3_400_400_18_2_.raw).")
        w, h, n, bpp = (int(m[k]) for k in ("w", "h", "n", "bpp"))
        if bpp != 2:
            raise ValueError("Solo se admiten archivos .raw de 16 bits.")
        if n * h * w > MAX_VOXELS:
            raise ValueError("El volumen es demasiado grande para procesarlo.")
        buf = path.read_bytes()
        if len(buf) != w * h * n * 2:
            raise ValueError("El contenido del archivo .raw no coincide con el tamaño que indica su nombre "
                             f"({n} cortes de {h}×{w}); puede estar incompleto o renombrado.")
        data = np.frombuffer(buf, dtype=">u2").reshape(n, h, w).astype(np.float32)
        vol = Volume(data, None, name)
    elif low.endswith((".nii", ".nii.gz")):
        import nibabel as nib

        try:
            img = nib.load(str(path))
            arr = np.asarray(img.dataobj, dtype=np.float32)
        except Exception as err:  # noqa: BLE001 - archivo dañado o que no es NIfTI
            raise ValueError("No se pudo leer el archivo NIfTI; puede estar dañado o incompleto.") from err
        if arr.ndim == 4:
            arr = arr[..., 0]
        if arr.ndim == 2:
            arr = arr[:, :, None]
        if arr.ndim != 3:
            raise ValueError("El archivo NIfTI no contiene un volumen de imagen (se esperan 3 dimensiones).")
        zooms = tuple(float(s) for s in img.header.get_zooms()[:3])
        spacing = zooms if len(zooms) == 3 and all(s > 0 for s in zooms) and zooms != (1.0, 1.0, 1.0) else None
        vol = Volume(arr.transpose(2, 1, 0), spacing, name)
    elif low.endswith(".npz"):
        try:
            d = np.load(path)
            key = "vol" if "vol" in d.files else d.files[0]
            arr = np.asarray(d[key], dtype=np.float32)
        except Exception as err:  # noqa: BLE001
            raise ValueError("No se pudo leer el archivo .npz.") from err
        if arr.ndim == 2:
            arr = arr[None]
        if arr.ndim != 3:
            raise ValueError("El archivo .npz no contiene un volumen de imagen (se esperan 3 dimensiones).")
        vol = Volume(arr, None, name)
    elif low.endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")):
        img = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)  # admite tildes en la ruta
        if img is None:
            raise ValueError("No se pudo leer la imagen; puede estar dañada.")
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
        vol = Volume(img.astype(np.float32)[None], None, name)
    elif low.endswith(".gz"):
        raise ValueError(f"El archivo comprimido no es un NIfTI (.nii.gz). {FORMATS_MSG}")
    elif low.endswith((".dcm", ".dicom", ".zip")):
        raise ValueError("Todavía no se admiten estudios DICOM; conviértalo antes a NIfTI (por ejemplo con "
                         f"dcm2niix o 3D Slicer). {FORMATS_MSG}")
    else:
        raise ValueError(f"Este tipo de archivo no se puede analizar. {FORMATS_MSG}")
    return validate_volume(vol)


def validate_volume(vol: Volume) -> Volume:
    """Comprueba que el volumen sea procesable; reemplaza valores no finitos por cero."""
    data = vol.data
    n, h, w = data.shape
    if n * h * w > MAX_VOXELS:
        raise ValueError("El volumen es demasiado grande para procesarlo.")
    if min(h, w) < MIN_SIDE and n < MIN_SIDE:
        raise ValueError(f"La imagen es demasiado pequeña ({h}×{w} píxeles) para delimitar la articulación.")
    if not np.isfinite(data).all():
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    if float(data.max()) - float(data.min()) < 1e-6:
        raise ValueError("La imagen está vacía (todos los píxeles tienen el mismo valor).")
    return Volume(np.ascontiguousarray(data, dtype=np.float32), vol.spacing, vol.name)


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
        # confianza por corte (probabilidad media dentro de la región) y cortes que conviene revisar
        conf = [float(prob[z][mask[z]].mean()) if mask[z].any() else None for z in range(mask.shape[0])]
        st["confianza_corte"] = conf
        st["cortes_revisar"] = [z for z, c in enumerate(conf) if c is not None and c < CONF_BAJA]
        st["segundos"] = time.time() - t0
        return {"vol01": vol01, "prob": prob, "labels": labels, "stats": st}


# Umbrales del semáforo de confianza (probabilidad media de la red dentro de la región segmentada)
CONF_ALTA = 0.80
CONF_BAJA = 0.65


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


def confidence_label(c: float) -> tuple[str, str]:
    """(clave, texto) del semáforo de confianza."""
    if c >= CONF_ALTA:
        return "alta", "alta"
    if c >= CONF_BAJA:
        return "media", "media"
    return "baja", "baja"


def summary_sheet(vol01: np.ndarray, labels: np.ndarray, name: str, st: dict, max_panels: int = 12,
                  panel: int = 300) -> np.ndarray:
    """Hoja resumen (RGB uint8) para guardar o imprimir: cabecera con los hallazgos y una rejilla con los cortes
    donde se delimitó la articulación (hasta ``max_panels``, repartidos de forma uniforme)."""
    import unicodedata

    from PIL import Image, ImageDraw, ImageFont

    # Fuente con tildes: se prueba con las habituales de Windows y Linux; si no hay ninguna, se usa la fuente
    # integrada de Pillow (sin tildes) y el texto se escribe sin ellas.
    ttf = None
    for cand in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            ImageFont.truetype(cand, 12)
            ttf = cand
            break
        except OSError:
            continue

    def font(size: int):
        if ttf:
            return ImageFont.truetype(ttf, size)
        try:
            return ImageFont.load_default(size=size)
        except TypeError:  # Pillow antiguo: fuente fija
            return ImageFont.load_default()

    def tx(text: str) -> str:
        if ttf:
            return text
        plain = unicodedata.normalize("NFKD", text.replace("·", "-").replace("×", "x"))
        return "".join(ch for ch in plain if not unicodedata.combining(ch))

    n = labels.shape[0]
    zs = [z for z in range(n) if labels[z].any()] or [n // 2]
    if len(zs) > max_panels:
        zs = [zs[i] for i in np.linspace(0, len(zs) - 1, max_panels).round().astype(int)]
    cols = min(4, len(zs))
    rows = int(np.ceil(len(zs) / cols))
    pad, head, foot = 16, 132, 44
    width = max(cols * panel + (cols + 1) * pad, 4 * panel + 5 * pad)
    height = head + rows * (panel + 30) + pad + foot
    sheet = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(sheet)
    ink, soft, blue = (40, 54, 69), (101, 113, 123), (0, 22, 152)

    d.rectangle([0, 0, width, 8], fill=blue)
    d.text((pad, 22), tx("Articulación sacroilíaca · resumen de la segmentación automática"), font=font(24),
           fill=blue)
    d.text((pad, 58), tx(f"Estudio: {name}   ·   {n} cortes de {labels.shape[1]}×{labels.shape[2]} píxeles"),
           font=font(16), fill=ink)
    line = f"Cortes con articulación: {st['cortes_con_asi']} de {n}"
    if st["cortes_con_asi"] > 0:
        line += f"   ·   Confianza media del modelo: {100 * st['confianza_media']:.0f} % " \
                f"({confidence_label(st['confianza_media'])[1]})"
    d.text((pad, 82), tx(line), font=font(16), fill=ink)
    x = pad
    for col, txt in ((COLOR_IZQ, "Lado izquierdo de la imagen"), (COLOR_DER, "Lado derecho de la imagen")):
        d.ellipse([x, 110, x + 12, 122], fill=col)
        d.text((x + 18, 106), txt, font=font(14), fill=soft)
        x += 18 + int(d.textlength(txt, font=font(14))) + 24

    for i, z in enumerate(zs):
        r, c = divmod(i, cols)
        x0 = pad + c * (panel + pad)
        y0 = head + r * (panel + 30)
        img = Image.fromarray(overlay(vol01[z], labels[z])).resize((panel, panel), Image.LANCZOS)
        sheet.paste(img, (x0, y0))
        conf = st.get("confianza_corte", [None] * n)[z]
        cap = f"Corte {z + 1} de {n}" + (f"  ·  confianza {100 * conf:.0f} %" if conf is not None else "")
        d.text((x0, y0 + panel + 5), tx(cap), font=font(14), fill=ink)

    d.text((pad, height - foot + 12), tx("Herramienta académica de investigación: no es un dispositivo médico ni "
           "reemplaza la valoración de un especialista. Delimita la anatomía; no indica sacroileítis."),
           font=font(13), fill=soft)
    return np.asarray(sheet)
