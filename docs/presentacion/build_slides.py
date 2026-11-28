"""Genera la presentación (12 min según la rúbrica) en .pptx con las cifras de results/tables.

Uso:  python docs/presentacion/build_slides.py  ->  docs/presentacion/ADL_202620_Presentacion_Grupo09.pptx
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
TAB, FIG = ROOT / "results" / "tables", ROOT / "results" / "figures"
OUT = Path(__file__).resolve().parent / "ADL_202620_Presentacion_Grupo09.pptx"

INDIGO = RGBColor(0x1F, 0x1B, 0x4D)
VIOLET = RGBColor(0x62, 0x50, 0xD6)
AQUA = RGBColor(0x1B, 0xAF, 0x7A)
BLUE = RGBColor(0x2A, 0x78, 0xD6)
ORANGE = RGBColor(0xEB, 0x68, 0x34)
INK = RGBColor(0x1A, 0x1A, 0x2E)
INK2 = RGBColor(0x52, 0x51, 0x4E)
LAV = RGBColor(0xEE, 0xEC, 0xFB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEAD, BODY = "Cambria", "Calibri"
PENDING = "—"


# ------------------------------------------------------------------ datos
def csv(name):
    f = TAB / name
    return pd.read_csv(f) if f.exists() else None


def f3(x, nd=2):
    return PENDING if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}".replace(".", ",")


EFF, AG = csv("annotation_effort.csv"), csv("annotation_agreement.csv")
CV = None
_frames = [pd.read_csv(TAB / f"cv_{t}_per_case.csv") for t in ("2d", "25d") if (TAB / f"cv_{t}_per_case.csv").exists()]
if _frames:
    CV = pd.concat(_frames, ignore_index=True)
TEST = csv("summary_2d_vs_25d.csv")
ABL = csv("cv_25d_scratch_per_case.csv")
CI = csv("summary_ci.csv")
PCMP = csv("prompt_comparison.csv")


def pstat(model, ptype):
    """Dice medio entre pacientes por tipo de indicación (para clics, el modo de salida más favorable)."""
    if PCMP is None:
        return None
    d = PCMP[PCMP.modelo == model]
    best = None
    for nm in ([ptype] if ptype == "box" else [f"{ptype}_multi", f"{ptype}_single"]):
        pc = d[d.prompt == nm].groupby("caso")["dice"].mean()
        if len(pc) and (best is None or pc.mean() > best):
            best = float(pc.mean())
    return best


def ci_lbl(name):
    if CI is None or name not in set(CI.nombre):
        return ""
    r = CI[CI.nombre == name].iloc[0]
    return f" (IC 95 %: {f3(r.ci_low)}–{f3(r.ci_high)})"


def cvm(mode, metric="dice", var="post"):
    if CV is None or mode not in set(CV.modo):
        return None, None
    d = CV[(CV.modo == mode) & (CV.variante == var)][metric]
    return float(d.mean()), float(d.std(ddof=1))


def agm(model, metric="dice", stage="inicial"):
    if AG is None or model not in set(AG.modelo):
        return None
    d = AG[(AG.modelo == model) & (AG.etapa == stage)][metric]
    return float(d.mean()) if len(d) == 9 else None


# ------------------------------------------------------------------ helpers
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def text(slide, x, y, w, h, runs, size=16, color=INK, font=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, name=None, spacing=1.0):
    """runs: str o lista de párrafos; cada párrafo es str o lista de (texto, {opciones})."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    paras = runs if isinstance(runs, list) else [runs]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        parts = para if isinstance(para, list) else [(para, {})]
        for t, opt in parts:
            r = p.add_run()
            r.text = t
            r.font.name = opt.get("font", font)
            r.font.size = Pt(opt.get("size", size))
            r.font.bold = opt.get("bold", bold)
            r.font.italic = opt.get("italic", False)
            r.font.color.rgb = opt.get("color", color)
        if isinstance(para, list) and para and para[0][1].get("space_after"):
            p.space_after = Pt(para[0][1]["space_after"])
    return tb


def title(slide, t, sub=None, dark=False):
    text(slide, 0.6, 0.38, 12.1, 0.8, t, size=34, font=HEAD, bold=True, color=WHITE if dark else INDIGO,
         name="Título")
    if sub:
        text(slide, 0.6, 1.13, 12.1, 0.45, sub, size=16, color=RGBColor(0xC9, 0xC5, 0xF2) if dark else INK2,
             name="Subtítulo")


def circle_num(slide, x, y, n, color=VIOLET, d=0.5):
    s = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    s.fill.solid()
    s.fill.fore_color.rgb = color
    s.line.fill.background()
    tf = s.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = str(n)
    r.font.size = Pt(16)
    r.font.bold = True
    r.font.name = BODY
    r.font.color.rgb = WHITE
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    s.name = f"Paso {n}"
    return s


def card(slide, x, y, w, h, fill=LAV, name=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.08
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    if name:
        s.name = name
    return s


def stat(slide, x, y, w, value, label, color=VIOLET, vsize=40):
    text(slide, x, y, w, 0.75, value, size=vsize, font=HEAD, bold=True, color=color)
    text(slide, x, y + 0.78, w, 0.7, label, size=13, color=INK2)


def picture(slide, path, x, y, w=None, h=None, name=None):
    if not Path(path).exists():
        text(slide, x, y, w or 4, 0.5, f"[falta {Path(path).name}]", size=12, color=ORANGE)
        return None
    kw = {}
    if w:
        kw["width"] = Inches(w)
    if h:
        kw["height"] = Inches(h)
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), **kw)
    pic.line.color.rgb = RGBColor(0xDD, 0xDB, 0xEE)
    pic.line.width = Pt(0.75)
    if name:
        pic.name = name
    return pic


def footer(slide, n, dark=False):
    text(slide, 0.6, 7.0, 9, 0.3, "MINE-4210 Análisis con Deep Learning · Grupo 09 · Universidad de los Andes",
         size=10, color=RGBColor(0xA9, 0xA5, 0xD6) if dark else RGBColor(0x89, 0x87, 0x81))
    text(slide, 12.2, 7.0, 0.6, 0.3, str(n), size=10, align=PP_ALIGN.RIGHT,
         color=RGBColor(0xA9, 0xA5, 0xD6) if dark else RGBColor(0x89, 0x87, 0x81))


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = t


# ------------------------------------------------------------------ diapositivas
def build():
    d25, d2 = cvm("2.5d"), cvm("2d")
    hd = cvm("2.5d", "hd95_px")
    med, sam = agm("medsam"), agm("sam")
    if EFF is not None:
        boxes = int(EFF.cajas_prompt.sum())
        sl_corr, sl_ref = int(EFF.cortes_corregidos.sum()), int(EFF.cortes_con_ASI.sum())
        ops = int(EFF.ops_manuales.sum())
        pct = f"{100 * sl_corr / sl_ref:.0f} %"
    else:
        boxes, sl_corr, sl_ref, ops, pct = 72, None, None, None, PENDING

    # 1. portada
    s = prs.slides.add_slide(BLANK)
    bg(s, INDIGO)
    text(s, 0.7, 1.2, 5.9, 2.6, "Segmentación de la articulación sacroilíaca en resonancia magnética",
         size=36, font=HEAD, bold=True, color=WHITE, spacing=0.95)
    text(s, 0.7, 3.9, 5.9, 0.9, "Anotación asistida con MedSAM y una red U-Net 2.5D", size=20,
         color=RGBColor(0xC9, 0xC5, 0xF2))
    text(s, 0.7, 4.95, 5.9, 1.7, [[("Cristian Ochoa · David Abril", {"bold": True})],
                                 [("Andrés Lamprea · Yefran Céspedes", {"bold": True})],
                                 "MINE-4210 Análisis con Deep Learning · Grupo 09",
                                 "Universidad de los Andes · en colaboración con la FSFB",
                                 "2 de diciembre de 2026"],
         size=14, color=WHITE)
    picture(s, FIG / "slide_hero.png", 6.95, 1.35, h=4.6, name="Imagen RM")
    notes(s, "Buenas tardes. Somos el grupo 9 y vamos a presentar cómo segmentamos automáticamente la "
             "articulación sacroilíaca en resonancia magnética usando pocos datos: primero construimos las "
             "anotaciones con ayuda de un modelo fundacional, MedSAM, y después entrenamos una U-Net 2.5D que "
             "desplegamos en una aplicación web.")

    # 2. problema
    s = prs.slides.add_slide(BLANK)
    bg(s, WHITE)
    title(s, "El problema", "La RM de las articulaciones sacroilíacas es clave, pero no hay datos anotados")
    items = [
        ("Espondiloartritis axial", "Dolor lumbar crónico en jóvenes; el diagnóstico se retrasa años. El edema "
                                    "óseo subcondral en RM define la sacroileítis activa (ASAS)."),
        ("Lectura experta y variable", "La interpretación depende del radiólogo. Delimitar la región articular "
                                       "permite análisis reproducibles y cuantitativos."),
        ("Sin datos anotados", "Único dataset público: 9 volúmenes de RM con supresión grasa (Gut, 2022), sin "
                               "máscaras ni espaciado de vóxel. Anotar a mano es costoso."),
    ]
    for i, (h, b) in enumerate(items):
        y = 1.95 + i * 1.55
        circle_num(s, 0.6, y + 0.05, i + 1)
        text(s, 1.3, y, 5.6, 0.45, h, size=20, bold=True, color=INDIGO)
        text(s, 1.3, y + 0.45, 5.6, 1.0, b, size=15, color=INK2)
    pic = picture(s, FIG / "fig_dataset.png", 7.35, 1.7, w=5.2, name="Dataset")
    cap_y = (pic.top + pic.height) / 914400 + 0.08 if pic is not None else 6.2
    text(s, 7.35, cap_y, 5.2, 0.35, "Un corte por paciente (9 volúmenes, 181 cortes de 400×400)", size=11,
         color=INK2)
    footer(s, 2)
    notes(s, "La espondiloartritis axial afecta a pacientes jóvenes y su diagnóstico suele tardar años. En RM, "
             "el hallazgo clave es el edema en el hueso junto a la articulación. Pero leer estas imágenes depende "
             "de la experiencia, y para automatizar cualquier análisis primero hay que delimitar la articulación. "
             "El reto: el único dataset público tiene 9 volúmenes y ninguna máscara.")

    # 3. propuesta
    s = prs.slides.add_slide(BLANK)
    bg(s, WHITE)
    title(s, "Nuestra propuesta", "Construir las anotaciones con un modelo fundacional y luego aprender a segmentar sin ayuda")
    picture(s, FIG / "fig_pipeline.png", 0.75, 1.85, w=11.8, name="Pipeline")
    card(s, 0.75, 6.0, 11.8, 0.75, name="Objetivo")
    text(s, 1.0, 6.1, 11.3, 0.55, [[("Objetivo: ", {"bold": True, "color": VIOLET}),
                                   ("evaluar la anotación asistida con SAM/MedSAM y la segmentación automática con "
                                    "U-Net 2D vs 2.5D, validando por paciente.", {})]], size=16,
         anchor=MSO_ANCHOR.MIDDLE)
    footer(s, 3)
    notes(s, "El flujo tiene dos etapas. Arriba, la anotación asistida: dibujamos pocas cajas, MedSAM propone "
             "máscaras y las corregimos con un protocolo que deja registro de cada cambio. Abajo, el aprendizaje: "
             "con esas máscaras entrenamos una U-Net, la evaluamos con validación cruzada por paciente y la "
             "desplegamos en una app.")

    # 4. anotación asistida
    s = prs.slides.add_slide(BLANK)
    bg(s, WHITE)
    title(s, "Anotación asistida: SAM vs MedSAM", "Las mismas cajas para ambos modelos; corrección registrada en JSON")
    stat(s, 0.6, 1.95, 3.6, f"{boxes} cajas", "dibujadas en 4 cortes clave por articulación → máscaras en 103 cortes")
    stat(s, 0.6, 3.45, 3.6, f"Dice {f3(med)}", f"MedSAM inicial vs. referencia (SAM: {f3(sam)})", color=BLUE)
    stat(s, 0.6, 4.95, 3.6, pct, f"de los cortes requirió corrección manual ({ops if ops is not None else PENDING} "
                                 "operaciones)", color=AQUA)
    pic = picture(s, FIG / "fig_annotation_examples.png", 4.35, 1.85, w=5.6, name="Ejemplos anotación")
    cap_y = (pic.top + pic.height) / 914400 + 0.1 if pic is not None else 5.0
    text(s, 4.35, cap_y, 5.6, 0.9, "Arriba P3: MedSAM rellena la caja (corregido con una caja ajustada). "
         "Abajo P6: MedSAM ya cumple el criterio. Nota: la referencia parte de MedSAM, lo que lo favorece "
         "en la comparación.", size=11, color=INK2)
    text(s, 10.2, 2.0, 2.6, 4.6, [
        [("Fallas de MedSAM", {"bold": True, "color": INDIGO, "size": 16, "space_after": 6})],
        [("• Edema extenso: rellena la caja", {"space_after": 4})],
        [("• Invade vasos o tejido blando vecino", {"space_after": 4})],
        [("• Cortes posteriores sin interfaz visible", {"space_after": 12})],
        [("SAM: máscaras delgadas y fragmentadas", {"color": ORANGE, "space_after": 12})],
        [("Caja vs. un clic (Dice)", {"bold": True, "color": INDIGO, "size": 16, "space_after": 4})],
        [(f"MedSAM: {f3(pstat('medsam', 'box'))} vs {f3(pstat('medsam', 'center'))}", {"space_after": 2})],
        [(f"SAM: {f3(pstat('sam', 'box'))} vs {f3(pstat('sam', 'center'))}", {})],
    ], size=14, color=INK2)
    footer(s, 4)
    notes(s, f"Con solo {boxes} cajas obtuvimos máscaras en 103 cortes. MedSAM coincidió con la referencia final "
             f"con un Dice de {f3(med)}, mejor que SAM. Solo hubo que corregir a mano el {pct} de los cortes, y "
             "los errores siguieron patrones claros: cuando hay edema extenso MedSAM rellena la caja, invade "
             "vasos y falla en los cortes posteriores. Ojo: la referencia sale de MedSAM, así que la comparación "
             "lo favorece, y no fue validada por un radiólogo.")

    # 5. modelo y validación
    s = prs.slides.add_slide(BLANK)
    bg(s, WHITE)
    title(s, "Modelo y validación", "U-Net con codificador ResNet18 (ImageNet); entrada 2.5D = 3 cortes adyacentes")
    picture(s, FIG / "fig_model_deploy.png", 0.6, 1.8, w=7.4, name="Modelo")
    folds = None
    ff = ROOT / "results" / "cv" / "25d" / "folds.json"
    if ff.exists():
        folds = json.loads(ff.read_text(encoding="utf-8"))
    y = 1.85
    text(s, 8.4, y, 4.4, 0.4, "Validación cruzada por paciente (3 folds)", size=16, bold=True, color=INDIGO)
    for k in range(3):
        card(s, 8.4, y + 0.55 + k * 0.62, 4.4, 0.5, fill=LAV)
        tst = ", ".join(c.replace("SIJ_", "P") for c in folds[k]) if folds else PENDING
        text(s, 8.55, y + 0.6 + k * 0.62, 4.2, 0.4, [[(f"Fold {k + 1}  ", {"bold": True, "color": VIOLET}),
                                                     (f"prueba: {tst}", {})]], size=13, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 8.4, 4.35, 4.4, 2.4, [
        [("• 5 pacientes de entrenamiento + 1 de validación", {"space_after": 4})],
        [("• Pérdida BCE + Dice; AdamW; aumento de datos", {"space_after": 4})],
        [("• Parada temprana (paciencia 8) sobre Dice de validación", {"space_after": 4})],
        [("• Mismas particiones para 2D y 2.5D → comparación pareada", {"space_after": 4})],
        [("• Ablación: la misma red sin preentrenamiento ImageNet", {})],
    ], size=13, color=INK2)
    card(s, 0.6, 4.6, 7.4, 1.25, name="Por qué 2.5D")
    text(s, 0.85, 4.7, 6.9, 1.05, [
        [("¿Por qué 2.5D? ", {"bold": True, "color": VIOLET}),
         ("los cortes vecinos aportan contexto para decidir dónde empieza y termina la articulación, sin el costo "
          "de una red 3D (entrenamos solo con CPU).", {})],
    ], size=15, color=INK2, anchor=MSO_ANCHOR.MIDDLE)
    footer(s, 5)
    notes(s, "La red es una U-Net con un codificador ResNet18 preentrenado. En la variante 2.5D la entrada son "
             "tres cortes vecinos, así la red ve contexto entre cortes; en la 2D, el mismo corte repetido. "
             "Evaluamos con validación cruzada por paciente: ningún paciente está a la vez en entrenamiento y en "
             "prueba, y cada uno se evalúa con un modelo que no lo vio.")

    # 6. resultados cuantitativos
    s = prs.slides.add_slide(BLANK)
    bg(s, WHITE)
    title(s, "Resultados", "Desempeño en prueba sobre los 9 pacientes (cada uno con el modelo que no lo vio)")
    stat(s, 0.6, 1.95, 3.6, f"{f3(d25[0])} ± {f3(d25[1])}", "Dice U-Net 2.5D" + ci_lbl("25d"), color=VIOLET,
         vsize=36)
    stat(s, 0.6, 3.4, 3.6, f"{f3(d2[0])} ± {f3(d2[1])}", "Dice U-Net 2D" + ci_lbl("2d"),
         color=RGBColor(0xB0, 0x78, 0x00), vsize=36)
    hd2 = cvm("2d", "hd95_px")
    stat(s, 0.6, 4.85, 3.6, f"{f3(hd[0], 1)} px", f"HD95 U-Net 2.5D (2D: {f3(hd2[0], 1)} px)", color=INDIGO,
         vsize=36)
    picture(s, FIG / "fig_cv_dice.png", 4.55, 1.85, w=8.2, name="Dice por paciente")
    note_cmp = ""
    if TEST is not None and d25[1] is not None and d2[1] is not None:
        t = TEST[TEST.variante == "post"].iloc[0]
        head = "Sin diferencia significativa" if t.p_valor >= 0.05 else "Diferencia significativa"
        stab = (f" · la 2.5D es más estable entre pacientes (DE {f3(d25[1], 3)} vs {f3(d2[1], 3)})"
                if d25[1] < d2[1] else "")
        msg = (f"{head}: 2.5D mejor en {int(t.pacientes_25d_mejor)} de 9 pacientes (Wilcoxon p = "
               f"{f3(t.p_valor, 3)}, exploratorio){stab}")
        if ABL is not None:
            da = ABL[ABL.variante == "post"]["dice"].mean()
            verb = "cae a" if da < d25[0] - 0.01 else ("sube a" if da > d25[0] + 0.01 else "queda en")
            msg += f" · sin preentrenamiento ImageNet el Dice {verb} {f3(da)}"
        note_cmp = (("La diferencia no es significativa. " if t.p_valor >= 0.05 else "La diferencia es significativa. ")
                    + ("La 2.5D fue más estable entre pacientes" if d25[1] < d2[1] else
                       "La 2D fue más estable entre pacientes")
                    + (" y la 2D tuvo una distancia de borde menor. " if hd2[0] < hd[0] else
                       " y la 2.5D tuvo una distancia de borde menor. "))
    else:
        msg = PENDING
    card(s, 4.55, 5.45, 8.2, 1.2, name="Comparación")
    text(s, 4.75, 5.5, 7.85, 1.1, msg, size=14, color=INDIGO, anchor=MSO_ANCHOR.MIDDLE)
    footer(s, 6)
    notes(s, f"En prueba, la U-Net 2.5D obtuvo un Dice de {f3(d25[0])} y la 2D de {f3(d2[0])}. {note_cmp}"
             "Cada punto es un paciente evaluado con el modelo que no lo vio; con nueve pacientes la comparación "
             "es exploratoria, y lo más importante es reportar la variabilidad entre pacientes.")

    # 7. cualitativos y curvas
    s = prs.slides.add_slide(BLANK)
    bg(s, WHITE)
    title(s, "¿Qué aprende la red?", "U-Net 2.5D: predicción (violeta) vs. referencia (aqua) y curvas de "
                                     "entrenamiento")
    picture(s, FIG / "fig_unet_examples.png", 0.6, 1.75, w=7.0, name="Ejemplos U-Net")
    picture(s, FIG / "slide_curves_25d.png", 8.0, 1.7, h=5.0, name="Curvas")
    pos = csv("error_by_position_25d.csv")
    if pos is not None:
        pos = pos.set_index("tercio")
        terc = pos.loc[["anterior", "medio", "posterior"], "dice_medio"]
        worst = terc.idxmin()
        pos_line = (f"• Dice por corte: anterior {f3(terc['anterior'])}, medio {f3(terc['medio'])}, posterior "
                    f"{f3(terc['posterior'])} → peor en el tercio {worst}")
    else:
        pos_line = "• Dice por corte según posición: " + PENDING
    text(s, 0.6, 4.6, 7.1, 1.9, [
        [("• La red reproduce la banda periarticular sin indicaciones del usuario", {"space_after": 4})],
        [(pos_line, {"space_after": 4})],
        [("• El Dice de validación fluctúa (un solo paciente): por eso parada temprana y ensamble", {})],
    ], size=14, color=INK2)
    footer(s, 7)
    notes(s, "Aquí se ve el mejor, el mediano y el peor paciente. La red aprende la banda alrededor de la "
             "articulación sin que nadie dibuje cajas. A la derecha, las curvas: la pérdida baja de forma "
             "estable pero el Dice de validación fluctúa porque se mide en un solo paciente; por eso usamos "
             "parada temprana y desplegamos el ensamble de los tres modelos.")

    # 8. aplicación
    s = prs.slides.add_slide(BLANK)
    bg(s, WHITE)
    title(s, "Aplicación para el usuario final", "Gradio · ejecución local · Docker")
    demo = FIG / "app_demo.gif"  # animación de respaldo (PowerPoint la reproduce en modo presentación)
    picture(s, demo if demo.exists() else FIG / "fig_app.png", 0.6, 1.7, h=5.1, name="App (demo animada)")
    steps = [("Cargar", "estudio NIfTI, .raw o imagen, o un caso de ejemplo"),
             ("Analizar", "ensamble de 3 U-Net 2.5D, ~6 s por volumen en CPU"),
             ("Revisar", "lectura rápida, semáforo de confianza y visor por corte"),
             ("Descargar", "resumen en imagen y máscara NIfTI")]
    for i, (h, b) in enumerate(steps):
        y = 1.9 + i * 1.05
        circle_num(s, 8.85, y, i + 1, color=AQUA)
        text(s, 9.5, y - 0.05, 3.3, 0.4, h, size=17, bold=True, color=INDIGO)
        text(s, 9.5, y + 0.33, 3.3, 0.6, b, size=13, color=INK2)
    text(s, 8.85, 6.25, 4.2, 0.5, "github.com/YefranC/segmentacion-asi-rm", size=12, color=INDIGO)
    footer(s, 8)
    notes(s, "La aplicación está pensada para un médico, con la paleta de la Fundación Santa Fe: carga el estudio "
             "o pulsa un caso de ejemplo, y en unos segundos ve una lectura rápida en una frase, los hallazgos en "
             "tarjetas (cortes con articulación, tamaño de cada lado y un semáforo con la confianza del modelo) y "
             "cada corte con la articulación delimitada; puede ver el mapa de confianza para saber dónde duda el "
             "modelo y descargar un resumen en imagen. La interfaz usa lenguaje clínico y se entiende sin "
             "explicaciones; si se carga un archivo que no sirve, lo dice con claridad. "
             "[Aquí hacemos la demo en vivo desde el portátil; si algo falla, la animación de esta diapositiva muestra "
             "la app funcionando.] Corre en cualquier computador sin GPU con un solo comando, o con Docker, y el "
             "código completo está en GitHub.")

    # 9. conclusiones
    s = prs.slides.add_slide(BLANK)
    bg(s, INDIGO)
    title(s, "Conclusiones y trabajo futuro", dark=True)
    cmp_item = None
    if TEST is not None and d25[1] is not None and d2[1] is not None:
        t = TEST[TEST.variante == "post"].iloc[0]
        if t.p_valor >= 0.05:
            cmp_item = f"2D y 2.5D similares (p = {f3(t.p_valor, 2)})" + ("; la 2.5D, más estable"
                                                                         if d25[1] < d2[1] else "")
        else:
            cmp_item = f"2.5D {'mejor' if t.dif_media > 0 else 'peor'} que 2D (p = {f3(t.p_valor, 3)})"
    hall = [f"MedSAM es un buen asistente: {boxes} cajas y {pct} de cortes corregidos",
            f"La U-Net 2.5D segmenta sin indicaciones (Dice {f3(d25[0])})"]
    if cmp_item:
        hall.append(cmp_item)
    hall.append("App lista para un usuario final")
    cols = [
        ("Hallazgos", hall),
        ("Limitaciones", ["Referencia sin validación de un radiólogo (estándar de plata)",
                          "9 pacientes, un solo protocolo, sin espaciado de vóxel",
                          "La referencia proviene de MedSAM (sesgo)"]),
        ("Trabajo futuro", ["Revisión por radiólogo de la FSFB", "Validación externa con la cohorte FSFB",
                            "Ajustar MedSAM con las máscaras; comparar con nnU-Net"]),
    ]
    for i, (h, items) in enumerate(cols):
        x = 0.6 + i * 4.1
        card(s, x, 1.6, 3.8, 3.95, fill=RGBColor(0x2C, 0x27, 0x66))
        text(s, x + 0.25, 1.8, 3.3, 0.5, h, size=22, bold=True, color=[AQUA, ORANGE, RGBColor(0xC9, 0xC5, 0xF2)][i])
        text(s, x + 0.25, 2.45, 3.3, 3.0, [[(f"• {it}", {"space_after": 9})] for it in items], size=15,
             color=WHITE)
    text(s, 0.6, 5.9, 12, 0.7, "¡Gracias! ¿Preguntas?", size=30, font=HEAD, bold=True, color=WHITE)
    footer(s, 9, dark=True)
    notes(s, "En resumen: MedSAM redujo mucho el esfuerzo de construir las anotaciones, y con ellas una U-Net "
             "2.5D aprende a segmentar la articulación sin ayuda y la dejamos en una app. Las limitaciones son "
             "claras: pocos pacientes y una referencia sin validación radiológica. Lo siguiente es la revisión por "
             "un radiólogo y la validación externa con la cohorte de la Fundación Santa Fe. Gracias.")

    prs.save(OUT)
    return OUT


if __name__ == "__main__":
    print(build())
