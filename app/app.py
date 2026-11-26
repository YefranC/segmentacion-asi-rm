"""App de demostración: segmentación automática de la articulación sacroilíaca en RM.

Ejecutar localmente:   python app/app.py      (abre http://127.0.0.1:7860)
Hugging Face Spaces:   python scripts/09_deploy_hf.py --space <usuario>/<nombre>   (ver docs/PENDIENTES_GRUPO.md)

La interfaz usa la paleta de colores de la Fundación Santa Fe de Bogotá (FSFB), institución con la que se
desarrolló el proyecto, y está pensada para que un médico la lea de un vistazo: hallazgos en tarjetas, un
semáforo de confianza y el visor de cortes como elemento principal.
"""
from __future__ import annotations

import html
import shutil
import tempfile
import time
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

from sij_infer import SIJSegmenter, Volume, load_volume, overlay, prob_overlay, save_mask_nifti

HERE = Path(__file__).resolve().parent
EXAMPLES = {p.name: p for p in sorted((HERE / "examples").glob("*")) if p.is_file()}
SEG = SIJSegmenter(HERE / "model")
CFG = SEG.cfg

# Máscaras para descargar: una carpeta por segmentación dentro de OUT_ROOT; las de más de una hora se borran
# para que el disco del servidor (p. ej. Hugging Face Spaces) no se llene con el uso.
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
.hero p {{ color: #dfe6ff !important; margin: 0 !important; font-size: 15.5px; max-width: 760px; }}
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

/* hallazgos */
.empty {{ border: 2px dashed #d5dbe6; border-radius: 14px; padding: 22px; text-align: center;
         color: {FSFB['texto']}; font-size: 14.5px; }}
.res-title {{ font-weight: 700; color: {FSFB['titulo']}; font-size: 16px; word-break: break-all; }}
.res-sub {{ color: {FSFB['texto']}; font-size: 13px; margin-bottom: 10px; }}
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

/* visor */
.viewer-head {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }}
.legend {{ display: flex; gap: 14px; flex-wrap: wrap; font-size: 13.5px; color: {FSFB['titulo']}; }}
.legend span {{ display: inline-flex; align-items: center; gap: 6px; background: {FSFB['fondo']};
               padding: 5px 11px; border-radius: 999px; }}
.ramp {{ width: 70px; height: 10px; border-radius: 6px; display: inline-block;
        background: linear-gradient(90deg, #001698, #009dac, #a1d23f, #ffd772); }}
#visor img {{ background: #0b0f1a; border-radius: 14px; }}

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

HERO = f"""
<div class="hero">
  <div style="z-index:1">
    <div class="over">Apoyo a la lectura de RM · Articulación sacroilíaca</div>
    <h1>Segmentación automática de la articulación sacroilíaca</h1>
    <p>Cargue una RM coronal oblicua de la pelvis (secuencia STIR). Una red U-Net {CFG['mode'].upper()} delimita la
       región periarticular —línea articular y hueso subcondral— en cada corte, sin dibujar cajas ni puntos.</p>
  </div>
  <div class="badge">🎓 Uso académico · No es un dispositivo médico</div>
</div>
"""


def step(n: int, title: str, sub: str = "") -> str:
    return (f'<div class="step"><div class="n">{n}</div><div><div class="t">{title}</div>'
            f'<div class="s">{sub}</div></div></div>')


EMPTY = '<div class="empty">Cargue un estudio o elija un caso de ejemplo:<br>aquí aparecerán los hallazgos.</div>'

LEGEND = """
<div class="viewer-head">
  <div class="step"><div class="n">3</div><div><div class="t">Visor de cortes</div>
    <div class="s">Se abre en el corte con mayor área segmentada</div></div></div>
  <div class="legend">
    <span><i class="dot" style="background:#5ac3f0"></i>Lado izquierdo de la imagen</span>
    <span><i class="dot" style="background:#e16e5f"></i>Lado derecho de la imagen</span>
    <span><i class="ramp"></i>Probabilidad baja → alta</span>
  </div>
</div>
"""

HELP = """
**Cómo usarla**
1. Cargue un volumen y pulse **Segmentar**, o elija un caso de ejemplo (se procesa al seleccionarlo).
2. Recorra los cortes (de anterior a posterior) con el control deslizante. El gráfico inferior muestra en qué cortes
   se detectó la articulación.
3. Si lo necesita, descargue la máscara en NIfTI para abrirla en un visor (ITK-SNAP, 3D Slicer).

**Formatos admitidos**
- `.raw` del dataset de Gut (2022): 16 bits big-endian, nombre `SIJ_<paciente>_<ancho>_<alto>_<cortes>_2_.raw`
- `.nii` / `.nii.gz` (NIfTI): si trae espaciado de vóxel, el tamaño se reporta en cm³
- `.png` / `.jpg`: un solo corte

**Cómo leer el resultado**
- <span style="color:#5ac3f0">●</span> azul: articulación del **lado izquierdo de la imagen**;
  <span style="color:#e16e5f">●</span> coral: **lado derecho de la imagen** (el dataset no incluye la orientación
  anatómica, por eso se habla de lados de la imagen).
- **Confianza media**: probabilidad promedio que la red asigna dentro de la región. *Alta* (≥ 80 %), *media*
  (65–80 %) o *baja* (< 65 %, conviene revisar el estudio con más cuidado).
- **Mapa de probabilidad**: muestra la confianza píxel a píxel (amarillo = alta, azul oscuro = baja). Zonas
  oscuras o fragmentadas señalan cortes que conviene revisar.
- La red se entrenó con 9 pacientes con sacroileítis y un solo protocolo; su desempeño en otros equipos no está
  validado.
"""


# ----------------------------------------------------------------------------------------- lógica

def dec(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def miles(x: int) -> str:
    return f"{x:,}".replace(",", ".")


def confidence_level(c: float) -> tuple[str, str]:
    if c >= 0.80:
        return "alta", "Alta"
    if c >= 0.65:
        return "media", "Media"
    return "baja", "Baja · revisar"


def alert(msg: str, error: bool = False) -> str:
    return f'<div class="alert{" err" if error else ""}">⚠️ {html.escape(msg)}</div>'


def summary_html(name: str, labels: np.ndarray, st: dict) -> str:
    n, h, w = labels.shape
    zs = np.nonzero(np.asarray(st["area_izq"]) + np.asarray(st["area_der"]))[0]
    if n == 1:
        rango = "imagen de un solo corte"
    elif len(zs):
        rango = f"cortes {zs.min()} a {zs.max()}"
    else:
        rango = "ninguno"
    if "volumen_mm3" in st:
        v = st["volumen_mm3"]
        izq, der, unidad = dec(v["izq"] / 1000), dec(v["der"] / 1000), "cm³"
    else:
        izq, der, unidad = miles(st["voxeles_izq"]), miles(st["voxeles_der"]), "vóxeles"
    parts = [f'<div class="res-title">Resultado: {html.escape(name)}</div>',
             f'<div class="res-sub">{n} cortes de {h}×{w} píxeles</div>',
             '<div class="kpis">',
             f'<div class="kpi cortes"><div class="l">Cortes con articulación</div>'
             f'<div class="v">{st["cortes_con_asi"]}<small> / {n}</small></div><div class="nt">{rango}</div></div>']
    if st["cortes_con_asi"] > 0:
        cls, txt = confidence_level(st["confianza_media"])
        parts.append(f'<div class="kpi conf"><div class="l">Confianza media de la red</div>'
                     f'<div class="v">{100 * st["confianza_media"]:.0f}<small> %</small></div>'
                     f'<div class="nt"><span class="pill {cls}">{txt}</span></div></div>')
    else:
        parts.append('<div class="kpi conf"><div class="l">Confianza media de la red</div>'
                     '<div class="v">—</div><div class="nt">sin región</div></div>')
    parts += [f'<div class="kpi izq"><div class="l"><i class="dot" style="background:#5ac3f0"></i>'
              f'Izquierda (imagen)</div><div class="v">{izq}</div><div class="nt">{unidad}</div></div>',
              f'<div class="kpi der"><div class="l"><i class="dot" style="background:#e16e5f"></i>'
              f'Derecha (imagen)</div><div class="v">{der}</div><div class="nt">{unidad}</div></div>',
              '</div>',
              f'<div class="meta">Procesado en {dec(st["segundos"])} s con un ensamble de {len(SEG.models)} '
              f'redes U-Net {CFG["mode"].upper()}.'
              + ("" if "volumen_mm3" in st else " El archivo no trae espaciado de vóxel: tamaño en vóxeles.")
              + "</div>"]
    if st["cortes_con_asi"] == 0:
        parts.append(alert("No se detectó la articulación. Verifique que la imagen sea una RM coronal oblicua "
                           "de la pelvis."))
    for aviso in st.get("avisos", []):
        parts.append(alert(f"{aviso} Revise el resultado con cuidado."))
    return "".join(parts)


def empty_outputs(msg_html: str):
    return (None, gr.update(maximum=1, value=0, interactive=False), msg_html, None,
            gr.update(value=None, visible=False), None)


def run(file_obj, example_name, progress=gr.Progress()):
    path = None
    if file_obj is not None:
        path = Path(file_obj if isinstance(file_obj, str) else file_obj.name)
    elif example_name:
        path = EXAMPLES[example_name]
    if path is None:
        return empty_outputs(alert("Cargue un archivo o elija un caso de ejemplo."))
    try:
        progress(0.05, desc="Leyendo el volumen…")
        vol: Volume = load_volume(path)
        progress(0.25, desc=f"Segmentando {vol.data.shape[0]} cortes con la U-Net…")
        res = SEG.segment(vol)
    except Exception as err:  # mostrar el error al usuario final de forma legible
        return empty_outputs(alert(f"No se pudo procesar el archivo: {err}", error=True))
    progress(0.9, desc="Preparando resultados…")

    labels, st = res["labels"], res["stats"]
    area = np.asarray(st["area_izq"]) + np.asarray(st["area_der"])
    z_best = int(np.argmax(area)) if area.max() > 0 else labels.shape[0] // 2
    state = {"vol01": res["vol01"], "labels": labels, "prob": res["prob"].astype(np.float16), "name": vol.name}

    out_dir = new_output_dir()
    stem = vol.name.split(".")[0]
    mask_path = save_mask_nifti(labels, out_dir / f"{stem}_mascara_ASI.nii.gz", vol.spacing)

    n = labels.shape[0]
    df = pd.DataFrame({
        "corte": np.repeat(np.arange(n), 2),
        "lado": ["Izquierda", "Derecha"] * n,
        "área (píxeles)": np.ravel(np.column_stack([st["area_izq"], st["area_der"]])),
    })
    img = overlay(res["vol01"][z_best], labels[z_best])
    return (img, gr.update(maximum=max(n - 1, 1), value=z_best, interactive=n > 1),
            summary_html(vol.name, labels, st), df, gr.update(value=str(mask_path), visible=True), state)


def on_example(example_name, progress=gr.Progress()):
    """Al elegir un ejemplo se limpia el archivo subido (para no confundirlos) y se segmenta de inmediato."""
    if not example_name:
        return (gr.skip(),) * 7
    return (None, *run(None, example_name, progress))


def show_slice(z, opacity, fill, show_prob, state):
    if not state:
        return None
    z = int(np.clip(z, 0, state["labels"].shape[0] - 1))
    if show_prob:
        return prob_overlay(state["vol01"][z], state["prob"][z], alpha=max(float(opacity), 0.3))
    return overlay(state["vol01"][z], state["labels"][z], alpha=float(opacity), fill=bool(fill))


# ----------------------------------------------------------------------------------------- interfaz

_enc = {"resnet18": "ResNet18", "resnet34": "ResNet34"}.get(CFG["encoder"], CFG["encoder"])
_dice = f"{CFG.get('cv_dice_mean', float('nan')):.3f} ± {CFG.get('cv_dice_std', float('nan')):.3f}".replace(".", ",")
FOOT = (
    f'<div class="foot"><b>Herramienta académica de investigación; no es un dispositivo médico</b> y no reemplaza '
    f'la valoración de un especialista.<br>Modelo: ensamble de {len(SEG.models)} U-Net {CFG["mode"].upper()} con '
    f'codificador {_enc} (ImageNet), entrenadas con máscaras generadas con MedSAM y corregidas · Dice en validación '
    f'cruzada por paciente: {_dice}.<br>Proyecto MINE-4210 Análisis con Deep Learning, Universidad de los Andes, '
    f'desarrollado en colaboración con la Fundación Santa Fe de Bogotá · Datos: Gut, D. (2022), Knee and '
    f'sacroiliac joints MRI scans, Mendeley Data, doi:10.17632/425fcppvkn.1 (CC BY 4.0).</div>'
)

with gr.Blocks(title="Segmentación ASI en RM", delete_cache=(3600, 3600)) as demo:
    state = gr.State(None)
    gr.HTML(HERO)
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=320, elem_classes="card"):
            gr.HTML(step(1, "Estudio", "Cargue el volumen o elija un caso de ejemplo"))
            file_in = gr.File(label="Volumen de RM (.raw, .nii, .nii.gz, .png, .jpg)",
                              file_types=[".raw", ".nii", ".gz", ".npz", ".png", ".jpg", ".jpeg"], height=170)
            ex = gr.Dropdown(choices=list(EXAMPLES), value=None, label="… o elija un caso de ejemplo",
                             info="Casos del dataset público de Gut (2022), CC BY 4.0. Se procesan al elegirlos.")
            btn = gr.Button("Segmentar", variant="primary", size="lg")
            gr.HTML(step(2, "Hallazgos", "Resumen cuantitativo de la segmentación"))
            summary = gr.HTML(EMPTY)
            dl = gr.DownloadButton("⬇ Descargar máscara (NIfTI)", visible=False, variant="secondary")
            with gr.Accordion("¿Cómo leer el resultado?", open=False):
                gr.Markdown(HELP)
        with gr.Column(scale=7, min_width=380, elem_classes="card"):
            gr.HTML(LEGEND)
            img = gr.Image(show_label=False, type="numpy", interactive=False, height=470,
                           buttons=["download", "fullscreen"], elem_id="visor")
            z = gr.Slider(0, 1, value=0, step=1, label="Corte (anterior → posterior)", interactive=False)
            with gr.Row():
                opacity = gr.Slider(0.0, 1.0, value=0.4, step=0.05, label="Opacidad del relleno", scale=3)
                with gr.Column(scale=4, min_width=220):
                    fill = gr.Checkbox(value=True, label="Rellenar la región (si no, solo el contorno)")
                    show_prob = gr.Checkbox(value=False, label="Ver mapa de probabilidad (confianza de la red)")
            plot = gr.LinePlot(x="corte", y="área (píxeles)", color="lado",
                               title="Área segmentada por corte (anterior → posterior)",
                               color_map={"Izquierda": "#5ac3f0", "Derecha": "#e16e5f"}, height=220)
    gr.HTML(FOOT)

    outs = [img, z, summary, plot, dl, state]
    view = [z, opacity, fill, show_prob, state]
    btn.click(run, [file_in, ex], outs).then(show_slice, view, img)
    ex.change(on_example, ex, [file_in, *outs]).then(show_slice, view, img)
    file_in.change(lambda f: gr.update(value=None) if f is not None else gr.skip(), file_in, ex)
    for comp in (z, opacity, fill, show_prob):
        comp.change(show_slice, view, img)

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS, js=FORCE_LIGHT)
