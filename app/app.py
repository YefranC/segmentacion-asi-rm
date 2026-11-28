"""App de demostración: segmentación automática de la articulación sacroilíaca en RM.

Ejecutar localmente:   python app/app.py      (abre http://127.0.0.1:7860)

La interfaz está pensada para un médico y debe poder usarse sin explicaciones ni documentación externa:
lenguaje clínico (los detalles técnicos quedan en un apartado plegado), casos de ejemplo a un clic, una
«lectura rápida» del resultado en una frase, semáforo de confianza, detalle por corte y un resumen
descargable en imagen. Usa la paleta de colores de la Fundación Santa Fe de Bogotá (FSFB), institución con
la que se desarrolló el proyecto.
"""
from __future__ import annotations

import html
import re
import shutil
import tempfile
import time
from functools import partial
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image

from sij_infer import (CONF_ALTA, CONF_BAJA, SIJSegmenter, Volume, load_volume, overlay, prob_overlay,
                       save_mask_nifti, summary_sheet)

HERE = Path(__file__).resolve().parent
SEG = SIJSegmenter(HERE / "model")
CFG = SEG.cfg


def _n_slices(path: Path) -> int | None:
    """Número de cortes de un ejemplo sin cargar el volumen (para rotular los botones)."""
    m = re.match(r"^[A-Za-z]+_\d+_\d+_\d+_(\d+)_\d+_\.raw$", path.name)
    if m:
        return int(m[1])
    try:
        import nibabel as nib

        return int(nib.load(str(path)).shape[2])
    except Exception:  # noqa: BLE001
        return None


EXAMPLES = [p for p in sorted((HERE / "examples").glob("*")) if p.is_file()]
EXAMPLE_LABELS = [f"Caso {i}" + (f" · {n} cortes" if (n := _n_slices(p)) else "") for i, p in enumerate(EXAMPLES, 1)]

# Archivos para descargar: una carpeta por análisis dentro de OUT_ROOT; las de más de una hora se borran
# para que el disco no se llene con el uso.
OUT_ROOT = Path(tempfile.gettempdir()) / "sij_app"
MAX_AGE_S = 3600


def new_output_dir() -> Path:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    now = time.time()
    for old in OUT_ROOT.iterdir():
        try:
            if old.is_dir() and now - old.stat().st_mtime > MAX_AGE_S:
                shutil.rmtree(old, ignore_errors=True)
        except OSError:
            pass  # otra petición pudo borrarla al mismo tiempo
    return Path(tempfile.mkdtemp(dir=OUT_ROOT))


# ----------------------------------------------------------------------------------------- estilo

# Paleta institucional de la FSFB (variables CSS de fundacionsantafedebogota.com)
FSFB = {
    "primario": "#001698", "primario_claro": "#001dcb", "primario_suave": "#e2e5f3",
    "azul": "#5ac3f0", "aqua": "#009dac", "verde": "#a1d23f", "coral": "#e16e5f",
    "titulo": "#283645", "texto": "#65717b", "fondo": "#f2f4f8", "aviso": "#ffd772",
}

THEME = gr.themes.Soft(
    primary_hue=gr.themes.Color(
        c50="#e2e5f3", c100="#c5cbe9", c200="#9aa5d9", c300="#6a78c6", c400="#4b5cb7", c500="#001dcb",
        c600="#001698", c700="#00127f", c800="#000f65", c900="#000b4c", c950="#000733", name="fsfb_azul"),
    secondary_hue=gr.themes.Color(
        c50="#e6f6f7", c100="#c6e9ec", c200="#8fd6dd", c300="#4fc0cb", c400="#00b5c6", c500="#009dac",
        c600="#008593", c700="#006e79", c800="#00565f", c900="#003f45", c950="#00282c", name="fsfb_aqua"),
    neutral_hue=gr.themes.Color(
        c50="#fafafb", c100="#f2f4f8", c200="#e2e6ec", c300="#c9d0d8", c400="#9aa4ae", c500="#65717b",
        c600="#4d5a66", c700="#3a4754", c800="#283645", c900="#1b2633", c950="#111a24", name="fsfb_gris"),
    font=[gr.themes.GoogleFont("Outfit"), "Arial", "sans-serif"],
    radius_size=gr.themes.sizes.radius_lg,
).set(
    body_background_fill=FSFB["fondo"],
    body_text_color=FSFB["titulo"],
    block_background_fill="#ffffff",
    block_border_width="0px",
    block_shadow="none",
    block_label_text_color=FSFB["texto"],
    block_title_text_color=FSFB["titulo"],
    button_primary_background_fill=FSFB["primario"],
    button_primary_background_fill_hover=FSFB["primario_claro"],
    button_primary_text_color="#ffffff",
    button_secondary_background_fill=FSFB["primario_suave"],
    button_secondary_background_fill_hover="#c5cbe9",
    button_secondary_text_color=FSFB["primario"],
    slider_color=FSFB["primario"],
    checkbox_background_color_selected=FSFB["primario"],
    checkbox_border_color_selected=FSFB["primario"],
    input_background_fill=FSFB["fondo"],
)

CSS = f"""
.gradio-container {{ max-width: 1320px !important; margin: 0 auto !important; }}
footer {{ display: none !important; }}

/* encabezado */
.hero {{ background: linear-gradient(120deg, {FSFB['primario_claro']} 0%, {FSFB['primario']} 55%, #000f65 100%);
        color: #fff; border-radius: 20px; padding: 26px 32px; display: flex; gap: 24px;
        align-items: center; justify-content: space-between; flex-wrap: wrap;
        box-shadow: 0 10px 30px rgba(0, 22, 152, .18); position: relative; overflow: hidden; }}
.hero::after {{ content: ""; position: absolute; right: -60px; top: -60px; width: 240px; height: 240px;
               border-radius: 50%; background: rgba(90, 195, 240, .18); }}
.hero .over {{ font-size: 13px; letter-spacing: .08em; text-transform: uppercase; color: {FSFB['azul']};
              font-weight: 600; }}
.hero h1 {{ color: #fff !important; font-size: 30px !important; margin: 4px 0 6px !important;
           font-weight: 700 !important; line-height: 1.15; }}
.hero p {{ color: #dfe6ff !important; margin: 0 !important; font-size: 15.5px; max-width: 780px; }}
.hero .badge {{ background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.35); color: #fff;
               padding: 9px 14px; border-radius: 999px; font-size: 13px; white-space: nowrap; z-index: 1; }}

/* tarjetas */
.card {{ background: #fff !important; border-radius: 18px !important; padding: 18px !important;
        box-shadow: 0 2px 14px rgba(40, 54, 69, .07) !important; border: 1px solid #e6e9f0 !important; }}
.step {{ display: flex; align-items: center; gap: 10px; margin: 2px 0 4px; }}
.step .n {{ width: 28px; height: 28px; border-radius: 50%; background: {FSFB['primario']}; color: #fff;
           display: grid; place-items: center; font-weight: 700; font-size: 14px; flex: none; }}
.step .t {{ font-weight: 700; color: {FSFB['titulo']}; font-size: 17px; }}
.step .s {{ color: {FSFB['texto']}; font-size: 13px; }}
.hint {{ color: {FSFB['texto']}; font-size: 13px; margin: 2px 2px 0; }}
.hint b {{ color: {FSFB['titulo']}; }}

/* hallazgos */
.empty {{ border: 2px dashed #d5dbe6; border-radius: 14px; padding: 20px; text-align: center;
         color: {FSFB['texto']}; font-size: 14.5px; }}
.res-title {{ font-weight: 700; color: {FSFB['titulo']}; font-size: 16px; word-break: break-all; }}
.res-sub {{ color: {FSFB['texto']}; font-size: 13px; margin-bottom: 10px; }}
.lectura {{ background: {FSFB['primario_suave']}; border-left: 5px solid {FSFB['primario']}; border-radius: 12px;
           padding: 11px 14px; color: {FSFB['titulo']}; font-size: 14.5px; line-height: 1.45; margin-bottom: 10px; }}
.lectura .lt {{ font-size: 12px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase;
               color: {FSFB['primario']}; margin-bottom: 3px; }}
.lectura .nd {{ color: {FSFB['texto']}; font-size: 13px; margin-top: 5px; }}
.kpis {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
.kpi {{ background: {FSFB['fondo']}; border-radius: 14px; padding: 12px 14px; border-left: 5px solid #c9d0d8; }}
.kpi .l {{ font-size: 12.5px; color: {FSFB['texto']}; display: flex; align-items: center; gap: 6px; }}
.kpi .v {{ font-size: 26px; font-weight: 700; color: {FSFB['titulo']}; line-height: 1.15; margin-top: 2px; }}
.kpi .v small {{ font-size: 14px; color: {FSFB['texto']}; font-weight: 500; }}
.kpi .nt {{ font-size: 12.5px; color: {FSFB['texto']}; }}
.kpi.izq {{ border-left-color: {FSFB['azul']}; }}
.kpi.der {{ border-left-color: {FSFB['coral']}; }}
.kpi.cortes {{ border-left-color: {FSFB['primario']}; }}
.dot {{ width: 11px; height: 11px; border-radius: 50%; display: inline-block; }}
.conf {{ border-left-color: {FSFB['verde']}; }}
.pill {{ display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; }}
.pill.alta {{ background: #eaf5d4; color: #4f6b18; }}
.pill.media {{ background: #fff3cf; color: #7a5a00; }}
.pill.baja {{ background: #fbe0dc; color: #a95347; }}
.meta {{ color: {FSFB['texto']}; font-size: 12.5px; margin-top: 10px; }}
.alert {{ background: #fff8e1; border: 1px solid {FSFB['aviso']}; color: #6b5200; border-radius: 12px;
         padding: 10px 12px; font-size: 13.5px; margin-top: 10px; }}
.alert.err {{ background: #fdecea; border-color: {FSFB['coral']}; color: #8a3a30; }}
.alert small {{ display: block; opacity: .75; margin-top: 4px; }}

/* visor */
.viewer-head {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }}
.legend {{ display: flex; gap: 10px; flex-wrap: wrap; font-size: 13.5px; color: {FSFB['titulo']}; }}
.legend span {{ display: inline-flex; align-items: center; gap: 6px; background: {FSFB['fondo']};
               padding: 5px 11px; border-radius: 999px; }}
.ramp {{ width: 60px; height: 10px; border-radius: 6px; display: inline-block;
        background: linear-gradient(90deg, #001698, #009dac, #a1d23f, #ffd772); }}
#visor img {{ background: #0b0f1a; border-radius: 14px; }}
.slice-cap {{ background: {FSFB['fondo']}; border-radius: 12px; padding: 9px 14px; font-size: 14px;
             color: {FSFB['titulo']}; display: flex; gap: 6px 16px; flex-wrap: wrap; align-items: center; }}
.slice-cap b {{ font-size: 15px; }}
.slice-cap .it {{ display: inline-flex; align-items: center; gap: 6px; color: {FSFB['texto']}; }}
.slice-cap .it strong {{ color: {FSFB['titulo']}; font-weight: 600; }}
.navbtn {{ align-self: center !important; flex-grow: 0 !important; }}
button.navbtn {{ height: 40px !important; white-space: nowrap; }}

/* pie */
.foot {{ color: {FSFB['texto']}; font-size: 12.5px; text-align: center; padding: 6px 10px 2px; line-height: 1.5; }}
.foot b {{ color: {FSFB['titulo']}; }}
"""

# La paleta se diseñó sobre fondo claro: se fuerza el modo claro aunque el sistema esté en modo oscuro.
FORCE_LIGHT = """
() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.href = url.href;
  }
}
"""

HERO = """
<div class="hero">
  <div style="z-index:1">
    <div class="over">Apoyo a la lectura de resonancia magnética</div>
    <h1>Delimitación automática de la articulación sacroilíaca</h1>
    <p>Cargue una resonancia magnética de las articulaciones sacroilíacas (plano coronal oblicuo, secuencia STIR).
       En unos segundos, un modelo de inteligencia artificial marca en cada corte la región de cada articulación:
       la línea articular y el hueso subcondral adyacente.</p>
  </div>
  <div class="badge">🎓 Uso académico · No es un dispositivo médico</div>
</div>
"""


def step(n: int, title: str, sub: str = "") -> str:
    return (f'<div class="step"><div class="n">{n}</div><div><div class="t">{title}</div>'
            f'<div class="s">{sub}</div></div></div>')


EMPTY = ('<div class="empty">Aquí aparecerá el resumen del análisis:<br>en cuántos cortes se encontró la '
         'articulación, su tamaño en cada lado y qué tan seguro está el modelo.</div>')

LEGEND = """
<div class="viewer-head">
  <div class="step"><div class="n">3</div><div><div class="t">Visor de cortes</div>
    <div class="s">Recorra el estudio de anterior a posterior</div></div></div>
  <div class="legend">
    <span><i class="dot" style="background:#5ac3f0"></i>Articulación del lado izquierdo de la imagen</span>
    <span><i class="dot" style="background:#e16e5f"></i>Lado derecho de la imagen</span>
  </div>
</div>
"""

VIEWS = ["Articulación delimitada", "Mapa de confianza", "Imagen original"]

HELP = f"""
**Pasos**
1. Cargue el estudio y pulse **Analizar estudio**, o pulse un **caso de ejemplo** para ver cómo funciona.
2. Lea el resumen en **Hallazgos**.
3. Recorra los cortes en el **visor** (con el control deslizante o los botones *Anterior* y *Siguiente*; *Corte
   principal* vuelve al corte donde la articulación se ve más grande) y, si lo necesita, descargue el resumen en
   imagen.

**Qué significa cada dato**
- **Cortes con articulación**: en cuántos cortes del estudio el modelo encontró la articulación.
- **Confianza del modelo**: qué tan seguro está el modelo de lo que marcó, de 0 a 100 %.
  *Alta* (≥ {100 * CONF_ALTA:.0f} %), *media* ({100 * CONF_BAJA:.0f}–{100 * CONF_ALTA:.0f} %) o *baja*
  (< {100 * CONF_BAJA:.0f} %). Con confianza baja conviene revisar el resultado con más cuidado.
- **Tamaño de cada lado**: volumen de la región marcada. Se expresa en cm³ cuando el archivo indica el tamaño físico
  de la imagen; si no lo indica, en *vóxeles* (los «píxeles» de un volumen).
- **Lado izquierdo / derecho de la imagen**: se refiere a la imagen tal como se ve en pantalla, porque los estudios
  de ejemplo no indican la orientación del paciente.

**Vistas del visor**
- *Articulación delimitada*: la región marcada, en azul (izquierda) y coral (derecha).
- *Mapa de confianza*: colorea cada punto según la seguridad del modelo (amarillo = alta, azul oscuro = baja). Las
  zonas oscuras o fragmentadas señalan dónde conviene mirar con más detalle.
- *Imagen original*: el corte sin marcas, para comparar.

**Límites de la herramienta**
- Delimita la anatomía; **no indica presencia ni ausencia de sacroileítis** ni de otras lesiones.
- El modelo se construyó con 9 estudios de un solo protocolo de adquisición; su desempeño en otros equipos no está
  validado. No es un dispositivo médico y no reemplaza la valoración de un especialista.
"""

_enc = {"resnet18": "ResNet18", "resnet34": "ResNet34"}.get(CFG["encoder"], CFG["encoder"])
_dice = f"{CFG.get('cv_dice_mean', float('nan')):.3f} ± {CFG.get('cv_dice_std', float('nan')):.3f}".replace(".", ",")
TECH = f"""
- **Modelo**: ensamble de {len(SEG.models)} redes U-Net {CFG['mode'].upper()} (cada corte se analiza junto con sus dos
  vecinos) con codificador {_enc} preentrenado en ImageNet.
- **Entrenamiento**: 9 volúmenes del conjunto público *Knee and sacroiliac joints MRI scans* (Gut, 2022; Mendeley Data;
  doi:10.17632/425fcppvkn.1; CC BY 4.0), con máscaras generadas con MedSAM y corregidas por el equipo.
- **Desempeño**: Dice {_dice} en validación cruzada por paciente (3 particiones).
- **Formatos de entrada**: NIfTI (`.nii`, `.nii.gz`), `.raw` de 16 bits del conjunto de Gut
  (`SIJ_<paciente>_<ancho>_<alto>_<cortes>_2_.raw`) o una imagen de un corte (`.png`, `.jpg`).
- **Descargas**: resumen en imagen (PNG) y máscara en NIfTI (0 = fondo, 1 = lado izquierdo, 2 = lado derecho de la
  imagen), que se abre en visores como 3D Slicer o ITK-SNAP.
- Los casos de ejemplo pertenecen al mismo conjunto público con el que se construyó el modelo.
"""

FOOT = (
    '<div class="foot"><b>Herramienta académica de investigación; no es un dispositivo médico</b> y no reemplaza la '
    'valoración de un especialista.<br>Proyecto del curso MINE-4210 Análisis con Deep Learning (Universidad de los '
    'Andes), desarrollado en colaboración con la Fundación Santa Fe de Bogotá.</div>'
)


# ----------------------------------------------------------------------------------------- lógica

def dec(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def miles(x: int) -> str:
    return f"{x:,}".replace(",", ".")


def lista(nums: list[int]) -> str:
    """[6, 7, 16] -> «6, 7 y 16»."""
    s = [str(v) for v in nums]
    return s[0] if len(s) == 1 else ", ".join(s[:-1]) + " y " + s[-1]


def confidence_level(c: float) -> tuple[str, str]:
    if c >= CONF_ALTA:
        return "alta", "Alta"
    if c >= CONF_BAJA:
        return "media", "Media"
    return "baja", "Baja · revisar"


def alert(msg: str, error: bool = False, detail: str = "") -> str:
    extra = f"<small>Detalle técnico: {html.escape(detail)}</small>" if detail else ""
    return f'<div class="alert{" err" if error else ""}">⚠️ {html.escape(msg)}{extra}</div>'


def quick_reading(n: int, st: dict) -> str:
    """Frase en lenguaje clínico que resume el resultado (la «lectura rápida»)."""
    k = st["cortes_con_asi"]
    if k == 0:
        return ""
    zs = np.nonzero(np.asarray(st["area_izq"]) + np.asarray(st["area_der"]))[0]
    izq, der = st["voxeles_izq"] > 0, st["voxeles_der"] > 0
    if izq and der:
        lados = "en <b>ambos lados</b> de la imagen"
    else:
        lados = f"<b>solo en el lado {'izquierdo' if izq else 'derecho'}</b> de la imagen"
    if n == 1:
        txt = f"Se delimitó la articulación sacroilíaca en la imagen, {lados}."
    else:
        txt = (f"Se delimitó la articulación sacroilíaca en <b>{k} de {n} cortes</b> "
               f"(del {zs.min() + 1} al {zs.max() + 1}), {lados}.")
    if not (izq and der):
        txt += " Compruebe que el estudio incluya las dos articulaciones."
    c = st["confianza_media"]
    pct = f"{100 * c:.0f} %"
    if c >= CONF_ALTA:
        txt += f" La confianza del modelo es <b>alta</b> ({pct})."
    elif c >= CONF_BAJA:
        txt += f" La confianza del modelo es <b>media</b> ({pct}): conviene revisar el resultado en el visor."
    else:
        txt += (f" La confianza del modelo es <b>baja</b> ({pct}): revise el resultado con cuidado; el estudio puede "
                "ser distinto de los que se usaron para construir el modelo.")
    rev = [z + 1 for z in st.get("cortes_revisar", [])]
    if rev and n > 1 and c >= CONF_BAJA:
        txt += (f" Conviene mirar con más detalle {'el corte' if len(rev) == 1 else 'los cortes'} {lista(rev)}, "
                "donde la confianza es menor.")
    return (f'<div class="lectura"><div class="lt">Lectura rápida</div>{txt}'
            '<div class="nd">El resultado delimita la anatomía: no indica presencia ni ausencia de sacroileítis.'
            '</div></div>')


def summary_html(name: str, labels: np.ndarray, st: dict) -> str:
    n, h, w = labels.shape
    zs = np.nonzero(np.asarray(st["area_izq"]) + np.asarray(st["area_der"]))[0]
    if n == 1:
        rango = "imagen de un solo corte"
    elif len(zs):
        rango = f"del corte {zs.min() + 1} al {zs.max() + 1}"
    else:
        rango = "ninguno"
    if "volumen_mm3" in st:
        v = st["volumen_mm3"]
        izq, der, unidad = dec(v["izq"] / 1000), dec(v["der"] / 1000), "cm³"
    else:
        izq, der, unidad = miles(st["voxeles_izq"]), miles(st["voxeles_der"]), "vóxeles"
    parts = [f'<div class="res-title">Resultado: {html.escape(name)}</div>',
             f'<div class="res-sub">{n} cortes de {h}×{w} píxeles · analizado en {dec(st["segundos"])} s</div>',
             quick_reading(n, st),
             '<div class="kpis">',
             f'<div class="kpi cortes"><div class="l">Cortes con articulación</div>'
             f'<div class="v">{st["cortes_con_asi"]}<small> / {n}</small></div><div class="nt">{rango}</div></div>']
    if st["cortes_con_asi"] > 0:
        cls, txt = confidence_level(st["confianza_media"])
        parts.append(f'<div class="kpi conf"><div class="l">Confianza media del modelo</div>'
                     f'<div class="v">{100 * st["confianza_media"]:.0f}<small> %</small></div>'
                     f'<div class="nt"><span class="pill {cls}">{txt}</span></div></div>')
    else:
        parts.append('<div class="kpi conf"><div class="l">Confianza media del modelo</div>'
                     '<div class="v">—</div><div class="nt">sin región</div></div>')
    parts += [f'<div class="kpi izq"><div class="l"><i class="dot" style="background:#5ac3f0"></i>'
              f'Tamaño · lado izquierdo</div><div class="v">{izq}</div><div class="nt">{unidad}</div></div>',
              f'<div class="kpi der"><div class="l"><i class="dot" style="background:#e16e5f"></i>'
              f'Tamaño · lado derecho</div><div class="v">{der}</div><div class="nt">{unidad}</div></div>',
              '</div>']
    if "volumen_mm3" not in st:
        parts.append('<div class="meta">El archivo no indica el tamaño físico de la imagen, por eso el tamaño se '
                     'expresa en vóxeles (los «píxeles» de un volumen) y no en cm³.</div>')
    if st["cortes_con_asi"] == 0:
        parts.append(alert("No se encontró la articulación sacroilíaca. Compruebe que el archivo sea una resonancia "
                           "magnética coronal oblicua de la pelvis."))
    for aviso in st.get("avisos", []):
        parts.append(alert(f"{aviso} Revise el resultado con cuidado."))
    return "".join(parts)


def slice_caption(z: int, state: dict) -> str:
    """Detalle del corte que se está viendo (z es el índice interno, desde 0)."""
    n = state["labels"].shape[0]
    a_l, a_r, conf = state["area_izq"][z], state["area_der"][z], state["conf"][z]
    head = f"<b>Corte {z + 1} de {n}</b>"
    if a_l + a_r == 0:
        return f'<div class="slice-cap">{head}<span class="it">En este corte no se delimitó la articulación.</span></div>'
    cls, txt = confidence_level(conf)
    return (f'<div class="slice-cap">{head}'
            f'<span class="it"><i class="dot" style="background:#5ac3f0"></i>Izquierda: '
            f'<strong>{miles(a_l)} px</strong></span>'
            f'<span class="it"><i class="dot" style="background:#e16e5f"></i>Derecha: '
            f'<strong>{miles(a_r)} px</strong></span>'
            f'<span class="it">Confianza en este corte: <strong>{100 * conf:.0f} %</strong> '
            f'<span class="pill {cls}">{txt}</span></span></div>')


N_OUT = 8  # img, z, summary, plot, dl_png, dl_nii, state, caption


def empty_outputs(msg_html: str):
    return (None, gr.update(minimum=1, maximum=2, value=1, interactive=False), msg_html, None,
            gr.update(value=None, visible=False), gr.update(value=None, visible=False), None, "")


def run_path(path: Path | None, progress=gr.Progress()):
    if path is None:
        return empty_outputs(alert("Primero cargue un estudio (paso 1) o pulse uno de los casos de ejemplo."))
    try:
        progress(0.05, desc="Leyendo el estudio…")
        vol: Volume = load_volume(path)
        progress(0.25, desc=f"Analizando {vol.data.shape[0]} cortes…")
        res = SEG.segment(vol)
        progress(0.9, desc="Preparando el resumen…")
        labels, st = res["labels"], res["stats"]
        n = labels.shape[0]
        area = np.asarray(st["area_izq"]) + np.asarray(st["area_der"])
        z_best = int(np.argmax(area)) if area.max() > 0 else n // 2
        state = {"vol01": res["vol01"], "labels": labels, "prob": res["prob"].astype(np.float16), "name": vol.name,
                 "area_izq": st["area_izq"], "area_der": st["area_der"], "conf": st["confianza_corte"],
                 "z_best": z_best}
        out_dir = new_output_dir()
        stem = vol.name.split(".")[0]
        mask_path = save_mask_nifti(labels, out_dir / f"{stem}_mascara_ASI.nii.gz", vol.spacing)
        sheet_path = out_dir / f"{stem}_resumen_ASI.png"
        Image.fromarray(summary_sheet(res["vol01"], labels, vol.name, st)).save(sheet_path)
        df = pd.DataFrame({
            "corte": np.repeat(np.arange(1, n + 1), 2),
            "lado": ["Izquierda", "Derecha"] * n,
            "área (píxeles)": np.ravel(np.column_stack([st["area_izq"], st["area_der"]])),
        })
        return (overlay(res["vol01"][z_best], labels[z_best]),
                gr.update(minimum=1, maximum=max(n, 2), value=z_best + 1, interactive=n > 1),
                summary_html(vol.name, labels, st), gr.update(value=df, x_lim=[1, max(n, 2)]),
                gr.update(value=str(sheet_path), visible=True), gr.update(value=str(mask_path), visible=True),
                state, slice_caption(z_best, state))
    except ValueError as err:  # problema del archivo, con un mensaje ya pensado para el usuario
        return empty_outputs(alert(str(err), error=True))
    except Exception as err:  # noqa: BLE001 - cualquier otro fallo se muestra sin romper la interfaz
        return empty_outputs(alert("No se pudo analizar el archivo. Compruebe que sea una resonancia magnética en uno "
                                   "de los formatos admitidos (NIfTI, .raw o imagen de un corte).", error=True,
                                   detail=f"{type(err).__name__}: {err}"))


def run_file(file_obj, progress=gr.Progress()):
    path = None if file_obj is None else Path(file_obj if isinstance(file_obj, str) else file_obj.name)
    return run_path(path, progress)


def run_example(i: int, progress=gr.Progress()):
    """Un caso de ejemplo se analiza de inmediato y limpia el archivo cargado (para no confundirlos)."""
    return (None, *run_path(EXAMPLES[i], progress))


def show_slice(z, view, opacity, contour, state):
    if not state:
        return None, ""
    zi = int(np.clip(int(z) - 1, 0, state["labels"].shape[0] - 1))
    sl = state["vol01"][zi]
    if view == VIEWS[1]:
        img = prob_overlay(sl, state["prob"][zi], alpha=max(float(opacity), 0.3))
    elif view == VIEWS[2]:
        img = overlay(sl, np.zeros_like(state["labels"][zi]))
    else:
        img = overlay(sl, state["labels"][zi], alpha=float(opacity), fill=not contour)
    return img, slice_caption(zi, state)


def move(z, state, delta: int = 1):
    if not state:
        return gr.skip()
    return int(np.clip(int(z) + delta, 1, state["labels"].shape[0]))


def go_best(state):
    return gr.skip() if not state else state["z_best"] + 1


# ----------------------------------------------------------------------------------------- interfaz

with gr.Blocks(title="Articulación sacroilíaca en RM", delete_cache=(3600, 3600)) as demo:
    state = gr.State(None)
    gr.HTML(HERO)
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=330, elem_classes="card"):
            gr.HTML(step(1, "Estudio", "Cargue una resonancia o pruebe con un caso de ejemplo"))
            file_in = gr.File(label="Resonancia magnética", height=150)
            gr.HTML('<div class="hint">Formatos: NIfTI (.nii, .nii.gz), .raw o una imagen de un corte '
                    '(.png, .jpg).</div>')
            btn = gr.Button("Analizar estudio", variant="primary", size="lg")
            gr.HTML('<div class="hint"><b>¿No tiene un estudio a mano?</b> Pulse un caso de ejemplo; '
                    'se analiza al instante.</div>')
            with gr.Row():
                ex_btns = [gr.Button(lbl, variant="secondary", size="sm", min_width=90) for lbl in EXAMPLE_LABELS]
            gr.HTML(step(2, "Hallazgos", "Resumen del análisis"))
            summary = gr.HTML(EMPTY)
            dl_png = gr.DownloadButton("⬇ Descargar resumen (imagen)", visible=False, variant="primary")
            dl_nii = gr.DownloadButton("⬇ Descargar máscara (NIfTI, para visores)", visible=False,
                                       variant="secondary", size="sm")
            with gr.Accordion("¿Cómo usar la herramienta y leer el resultado?", open=False):
                gr.Markdown(HELP)
            with gr.Accordion("Detalles técnicos del modelo", open=False):
                gr.Markdown(TECH)
        with gr.Column(scale=7, min_width=380, elem_classes="card"):
            gr.HTML(LEGEND)
            img = gr.Image(show_label=False, type="numpy", interactive=False, height=470,
                           buttons=["download", "fullscreen"], elem_id="visor",
                           placeholder="Aquí verá cada corte con la articulación marcada.\n\n"
                                       "Cargue un estudio o pulse un caso de ejemplo.")
            caption = gr.HTML("")
            with gr.Row():
                prev_b = gr.Button("◀ Anterior", size="sm", min_width=96, scale=0, elem_classes="navbtn")
                z = gr.Slider(1, 2, value=1, step=1, label="Corte (anterior → posterior)", interactive=False, scale=6)
                next_b = gr.Button("Siguiente ▶", size="sm", min_width=96, scale=0, elem_classes="navbtn")
                best_b = gr.Button("★ Corte principal", size="sm", min_width=130, scale=0, elem_classes="navbtn")
            view = gr.Radio(VIEWS, value=VIEWS[0], label="Vista")
            with gr.Row():
                opacity = gr.Slider(0.0, 1.0, value=0.4, step=0.05, label="Intensidad del color", scale=3)
                contour = gr.Checkbox(value=False, label="Mostrar solo el contorno", scale=2, min_width=220)
            plot = gr.LinePlot(x="corte", y="área (píxeles)", color="lado",
                               title="Tamaño de la articulación en cada corte (anterior → posterior)",
                               color_map={"Izquierda": "#5ac3f0", "Derecha": "#e16e5f"}, height=220)
    gr.HTML(FOOT)

    outs = [img, z, summary, plot, dl_png, dl_nii, state, caption]
    assert len(outs) == N_OUT
    view_in = [z, view, opacity, contour, state]
    view_out = [img, caption]
    btn.click(run_file, file_in, outs).then(show_slice, view_in, view_out)
    for i, b in enumerate(ex_btns):
        b.click(partial(run_example, i), None, [file_in, *outs]).then(show_slice, view_in, view_out)
    for comp in (z, view, opacity, contour):
        comp.change(show_slice, view_in, view_out)
    prev_b.click(partial(move, delta=-1), [z, state], z)
    next_b.click(partial(move, delta=1), [z, state], z)
    best_b.click(go_best, state, z)

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS, js=FORCE_LIGHT, max_file_size="300mb")
