"""App de demostración: segmentación automática de la articulación sacroilíaca en RM.

Ejecutar localmente:   python app/app.py      (abre http://127.0.0.1:7860)
Hugging Face Spaces:   python scripts/09_deploy_hf.py --space <usuario>/<nombre>   (ver docs/PENDIENTES_GRUPO.md)
"""
from __future__ import annotations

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

DISCLAIMER = (
    "Herramienta académica de investigación (MINE-4210, Universidad de los Andes). **No es un dispositivo "
    "médico** y no reemplaza la valoración de un especialista."
)

INTRO = f"""
# Segmentación de la articulación sacroilíaca en RM
Sube un volumen de resonancia magnética coronal oblicua de la pelvis (secuencia con supresión grasa, tipo STIR) y la red
U-Net {CFG['mode'].upper()} delimitará automáticamente la **región articular sacroilíaca** (línea articular y hueso
subcondral adyacente) en cada corte, sin necesidad de dibujar cajas ni puntos.

{DISCLAIMER}
"""

HELP = """
**Cómo usarla**
1. Sube un volumen y pulsa **Segmentar**, o elige un caso de ejemplo (se procesa al seleccionarlo).
2. Recorre los cortes con el control deslizante; el gráfico muestra en qué cortes se detectó la articulación.
3. Si la necesitas, descarga la máscara en NIfTI para abrirla en un visor (ITK-SNAP, 3D Slicer).

**Formatos admitidos**
- `.raw` del dataset de Gut (2022): 16 bits big-endian, nombre `SIJ_<paciente>_<ancho>_<alto>_<cortes>_2_.raw`
- `.nii` / `.nii.gz` (NIfTI): si trae espaciado de vóxel, se reporta el volumen en cm³
- `.png` / `.jpg`: un solo corte

**Cómo leer el resultado**
- <span style="color:#2a78d6">■</span> azul: articulación del **lado izquierdo de la imagen**;
  <span style="color:#eb6834">■</span> naranja: **lado derecho de la imagen** (el dataset no incluye la orientación anatómica).
- **Mapa de probabilidad**: muestra la confianza de la red en cada píxel (amarillo = alta, morado = baja).
  Zonas moradas o fragmentadas señalan cortes que conviene revisar con más cuidado.
- La red se entrenó con 9 pacientes con sacroileítis y un solo protocolo; su desempeño en otros equipos no está validado.
"""


def dec(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def miles(x: int) -> str:
    return f"{x:,}".replace(",", ".")


def empty_outputs(msg: str):
    return (None, gr.update(maximum=1, value=0, interactive=False), msg, None,
            gr.update(value=None, visible=False), None)


def run(file_obj, example_name, progress=gr.Progress()):
    path = None
    if file_obj is not None:
        path = Path(file_obj if isinstance(file_obj, str) else file_obj.name)
    elif example_name:
        path = EXAMPLES[example_name]
    if path is None:
        return empty_outputs("⚠️ Sube un archivo o elige un ejemplo.")
    try:
        progress(0.05, desc="Leyendo el volumen…")
        vol: Volume = load_volume(path)
        progress(0.25, desc=f"Segmentando {vol.data.shape[0]} cortes con la U-Net…")
        res = SEG.segment(vol)
    except Exception as err:  # mostrar el error al usuario final de forma legible
        return empty_outputs(f"⚠️ No se pudo procesar el archivo: {err}")
    progress(0.9, desc="Preparando resultados…")

    labels, st = res["labels"], res["stats"]
    area = np.asarray(st["area_izq"]) + np.asarray(st["area_der"])
    z_best = int(np.argmax(area)) if area.max() > 0 else labels.shape[0] // 2
    state = {"vol01": res["vol01"], "labels": labels, "prob": res["prob"].astype(np.float16), "name": vol.name}

    out_dir = new_output_dir()
    stem = vol.name.split(".")[0]
    mask_path = save_mask_nifti(labels, out_dir / f"{stem}_mascara_ASI.nii.gz", vol.spacing)

    n, h, w = labels.shape
    lines = [f"### Resultado: `{vol.name}`",
             f"- Volumen: **{n} cortes** de {h}×{w} píxeles",
             f"- Cortes con articulación detectada: **{st['cortes_con_asi']} de {n}**",
             f"- Tamaño de la región segmentada: **{miles(st['voxeles_total'])} vóxeles** "
             f"(izquierda {miles(st['voxeles_izq'])} · derecha {miles(st['voxeles_der'])})"]
    if "volumen_mm3" in st:
        v = st["volumen_mm3"]
        lines.append(f"- Volumen estimado: **{dec(v['total'] / 1000)} cm³** "
                     f"(izq. {dec(v['izq'] / 1000)} · der. {dec(v['der'] / 1000)})")
    else:
        lines.append("- El archivo no trae espaciado de vóxel: el tamaño se reporta en vóxeles.")
    if st["cortes_con_asi"] > 0:
        lines.append(f"- Confianza media de la red dentro de la región: **{100 * st['confianza_media']:.0f} %** "
                     f"· procesado en {dec(st['segundos'])} s")
    else:
        lines.append("\n⚠️ No se detectó la articulación. Verifique que la imagen sea una RM coronal oblicua de la pelvis.")
    for aviso in st.get("avisos", []):
        lines.append(f"\n⚠️ {aviso} Revise el resultado con cuidado.")
    summary = "\n".join(lines)

    df = pd.DataFrame({
        "corte": np.repeat(np.arange(n), 2),
        "lado": ["Izquierda", "Derecha"] * n,
        "área (píxeles)": np.ravel(np.column_stack([st["area_izq"], st["area_der"]])),
    })
    img = overlay(res["vol01"][z_best], labels[z_best])
    return (img, gr.update(maximum=max(n - 1, 1), value=z_best, interactive=n > 1), summary, df,
            gr.update(value=str(mask_path), visible=True), state)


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


with gr.Blocks(title="Segmentación ASI en RM") as demo:
    state = gr.State(None)
    gr.Markdown(INTRO)
    with gr.Row():
        with gr.Column(scale=1, min_width=300):
            file_in = gr.File(label="1. Sube el volumen", file_types=[".raw", ".nii", ".gz", ".npz", ".png", ".jpg", ".jpeg"])
            ex = gr.Dropdown(choices=list(EXAMPLES), value=None, label="… o elige un caso de ejemplo",
                             info="Casos del dataset público de Gut (2022), CC BY 4.0. Se procesan al elegirlos.")
            btn = gr.Button("2. Segmentar", variant="primary")
            summary = gr.Markdown("Los resultados aparecerán aquí.")
            dl = gr.DownloadButton("Descargar máscara (NIfTI)", visible=False)
            with gr.Accordion("Ayuda", open=False):
                gr.Markdown(HELP)
        with gr.Column(scale=2, min_width=360):
            img = gr.Image(label="Corte con la segmentación superpuesta", type="numpy", interactive=False,
                           height=410, buttons=["download", "fullscreen"])
            z = gr.Slider(0, 1, value=0, step=1, label="Corte", interactive=False)
            with gr.Row():
                opacity = gr.Slider(0.0, 1.0, value=0.4, step=0.05, label="Opacidad del relleno")
                with gr.Column(min_width=220):
                    fill = gr.Checkbox(value=True, label="Rellenar región (si no, solo contorno)")
                    show_prob = gr.Checkbox(value=False, label="Ver mapa de probabilidad (confianza de la red)")
            plot = gr.LinePlot(x="corte", y="área (píxeles)", color="lado", title="Área segmentada por corte",
                               color_map={"Izquierda": "#2a78d6", "Derecha": "#eb6834"}, height=210)

    outs = [img, z, summary, plot, dl, state]
    view = [z, opacity, fill, show_prob, state]
    btn.click(run, [file_in, ex], outs).then(show_slice, view, img)
    ex.change(on_example, ex, [file_in, *outs]).then(show_slice, view, img)
    file_in.change(lambda f: gr.update(value=None) if f is not None else gr.skip(), file_in, ex)
    for comp in (z, opacity, fill, show_prob):
        comp.change(show_slice, view, img)
    _enc = {"resnet18": "ResNet18", "resnet34": "ResNet34"}.get(CFG["encoder"], CFG["encoder"])
    _dice = f"{CFG.get('cv_dice_mean', float('nan')):.3f} ± {CFG.get('cv_dice_std', float('nan')):.3f}".replace(".", ",")
    gr.Markdown(
        f"<small>Modelo: ensamble de {len(SEG.models)} U-Net {CFG['mode'].upper()} con codificador {_enc} "
        f"(ImageNet), entrenadas con máscaras generadas con MedSAM y corregidas. Dice en validación cruzada por "
        f"paciente: {_dice}. "
        f"Datos: Gut, D. (2022). Knee and sacroiliac joints MRI scans. Mendeley Data. doi:10.17632/425fcppvkn.1</small>"
    )

if __name__ == "__main__":
    try:  # Gradio 6: el tema se pasa a launch()
        demo.launch(theme=gr.themes.Soft(primary_hue="indigo"))
    except TypeError:  # versiones anteriores
        demo.launch()
