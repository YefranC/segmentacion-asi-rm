"""Genera el artículo de la Fase 2 en Word (.docx) a partir de los resultados del pipeline.

Todas las cifras se leen de results/tables/*.csv para que el texto y los resultados sean
consistentes. Los datos que deben completar los autores quedan resaltados en amarillo.

Uso:  python docs/articulo/build_article.py   ->  docs/articulo/ADL_202620_Etapa2_Grupo09.docx
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
OUT = Path(__file__).resolve().parent / "ADL_202620_Etapa2_Grupo09.docx"
FONT = "Times New Roman"
PENDING = "[pendiente]"
MARGIN_CM = 1.65                               # plantilla IEEE del curso
COL_GAP_CM = 0.51
TEXT_W_CM = 21.59 - 2 * MARGIN_CM              # ancho útil a una columna (18,29 cm)
COL_W_CM = (TEXT_W_CM - COL_GAP_CM) / 2        # ancho de cada columna (8,89 cm)


# ----------------------------------------------------------------------------- datos

def read_csv(name: str) -> pd.DataFrame | None:
    f = TAB / name
    return pd.read_csv(f) if f.exists() else None


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return PENDING
    return f"{x:.{nd}f}".replace(".", ",").replace("-", "−")  # coma decimal y signo menos tipográfico


def pm(mean, sd, nd=3):
    return f"{fmt(mean, nd)} ± {fmt(sd, nd)}"


class R:
    """Resultados disponibles (o None si aún no existen)."""
    eda = read_csv("eda_volumes.csv")
    effort = read_csv("annotation_effort.csv")
    agree = read_csv("annotation_agreement.csv")
    cv = None
    frames = [pd.read_csv(TAB / f"cv_{t}_per_case.csv") for t in ("2d", "25d")
              if (TAB / f"cv_{t}_per_case.csv").exists()]
    if frames:
        cv = pd.concat(frames, ignore_index=True)
    abl = read_csv("cv_25d_scratch_per_case.csv")
    test = read_csv("summary_2d_vs_25d.csv")
    abl_test = read_csv("summary_ablation.csv")
    ci = read_csv("summary_ci.csv")
    thr = read_csv("threshold_sensitivity_25d.csv")
    prompt_cmp = read_csv("prompt_comparison.csv")
    review = None
    f = ROOT / "docs" / "revision_mascaras.csv"
    if f.exists():
        review = pd.read_csv(f, dtype=str).fillna("")
    final_cfg = None
    f = ROOT / "app" / "model" / "config.json"
    if f.exists():
        final_cfg = json.loads(f.read_text(encoding="utf-8"))


def cv_stat(mode: str, variant: str, metric: str):
    if R.cv is None or mode not in set(R.cv.modo):
        return None, None
    d = R.cv[(R.cv.modo == mode) & (R.cv.variante == variant)][metric]
    return float(d.mean()), float(d.std(ddof=1))


def prompt_stat(model: str, ptype: str):
    """Dice (media, DE entre pacientes) para un modelo y un tipo de indicación. Para los clics se usa el modo
    de salida más favorable de cada modelo (multi o single)."""
    if R.prompt_cmp is None:
        return None, None
    d = R.prompt_cmp[R.prompt_cmp.modelo == model]
    names = [ptype] if ptype == "box" else [f"{ptype}_multi", f"{ptype}_single"]
    best = None
    for nm in names:
        pc = d[d.prompt == nm].groupby("caso")["dice"].mean()
        if len(pc) and (best is None or pc.mean() > best.mean()):
            best = pc
    return (float(best.mean()), float(best.std(ddof=1))) if best is not None else (None, None)


def ci_of(name: str):
    if R.ci is None or name not in set(R.ci.nombre):
        return None, None
    r = R.ci[R.ci.nombre == name].iloc[0]
    return float(r.ci_low), float(r.ci_high)


def abl_stat(metric: str = "dice"):
    if R.abl is None:
        return None, None
    d = R.abl[R.abl.variante == "post"][metric]
    return float(d.mean()), float(d.std(ddof=1))


def review_sentence() -> str:
    """Resultado de la revisión del equipo (docs/revision_mascaras.csv) o un marcador para completarla."""
    if R.review is not None and "acepta_sin_cambios" in R.review:
        filled = R.review[R.review.acepta_sin_cambios.str.strip().str.upper().isin(["S", "N"])]
        if len(filled):
            ok = int((filled.acepta_sin_cambios.str.strip().str.upper() == "S").sum())
            return (f" Después, el equipo revisó {len(filled)} de las {len(R.review)} articulaciones (9 pacientes × 2 "
                    f"lados) en las hojas de control y aceptó sin cambios {ok} ({100 * ok / len(filled):.0f} %).")
    return ""  # revisión opcional: si el equipo no llena docs/revision_mascaras.csv, no se menciona


def pos_sentence() -> str:
    """Oración con el Dice por corte según la posición en la articulación (si existe el análisis)."""
    f = TAB / "error_by_position_25d.csv"
    if not f.exists():
        return ""
    pos = pd.read_csv(f).set_index("tercio")
    t = pos.loc[["anterior", "medio", "posterior"], "dice_medio"]
    fuera = int(pos.loc["fuera del rango", "vox_fuera"]) if "fuera del rango" in pos.index else 0
    n_fuera = int(pos.loc["fuera del rango", "cortes"]) if "fuera del rango" in pos.index else 0
    fuera_txt = f"{fuera:,}".replace(",", ".")
    return (f" Por posición dentro de la articulación, el Dice medio por corte fue {fmt(t['anterior'])} en el "
            f"tercio anterior, {fmt(t['medio'])} en el medio y {fmt(t['posterior'])} en el posterior, es decir, "
            f"el peor desempeño se dio en el tercio {t.idxmin()}; en los {n_fuera} cortes sin articulación la red "
            f"predijo en total {fuera_txt} vóxeles.")


def agree_stat(model: str, stage: str, metric: str):
    if R.agree is None or model not in set(R.agree.modelo):
        return None, None
    d = R.agree[(R.agree.modelo == model) & (R.agree.etapa == stage)][metric]
    if len(d) < 9:
        return None, None
    return float(d.mean()), float(d.std(ddof=1))


# ----------------------------------------------------------------------------- formato

def set_cell_border(cell, **edges):
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge, val in edges.items():
        el = OxmlElement(f"w:{edge}")
        for k, v in val.items():
            el.set(qn(f"w:{k}"), str(v))
        borders.append(el)


def set_cell_margins(table, top=40, bottom=40, left=80, right=80):
    tbl_pr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for k, v in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        el = OxmlElement(f"w:{k}")
        el.set(qn("w:w"), str(v))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tbl_pr.append(mar)


def roman(n: int) -> str:
    """Número romano (las tablas IEEE se numeran así: Tabla I, II, ...)."""
    out = ""
    for v, s in ((10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
        while n >= v:
            out += s
            n -= v
    return out


def set_columns(section, n: int) -> None:
    cols = section._sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        section._sectPr.append(cols)
    cols.set(qn("w:num"), str(n))
    cols.set(qn("w:space"), str(int(COL_GAP_CM * 567)))  # en twips


def style_doc(doc: Document) -> None:
    """Formato de la plantilla IEEE del curso: carta, márgenes de 1,78/1,65 cm, Times New Roman 10 pt, dos
    columnas separadas 0,51 cm, títulos de sección en versalitas centrados y subsecciones en cursiva."""
    st = doc.styles["Normal"]
    st.font.name = FONT
    st.font.size = Pt(10)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    lang = OxmlElement("w:lang")
    lang.set(qn("w:val"), "es-CO")
    st.element.rPr.append(lang)
    pf = st.paragraph_format
    pf.space_after = Pt(0)
    pf.space_before = Pt(0)
    pf.line_spacing = 1.0
    for name, before, after, small_caps, italic, align in (
            ("Heading 1", 8, 4, True, False, WD_ALIGN_PARAGRAPH.CENTER),
            ("Heading 2", 4, 2, False, True, WD_ALIGN_PARAGRAPH.LEFT)):
        h = doc.styles[name]
        h.font.name = FONT
        h.font.size = Pt(10)
        h.font.bold = False
        h.font.italic = italic
        h.font.small_caps = small_caps
        h.paragraph_format.alignment = align
        h.font.color.rgb = RGBColor(0, 0, 0)
        rpr = h.element.get_or_add_rPr()
        rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts")
            rpr.append(rf)
        for att in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            if rf.get(qn(att)) is not None:
                del rf.attrib[qn(att)]
        for att in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rf.set(qn(att), FONT)
        h.paragraph_format.space_before = Pt(before)
        h.paragraph_format.space_after = Pt(after)
        h.paragraph_format.keep_with_next = True
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.59), Cm(27.94)  # carta
    sec.left_margin = sec.right_margin = Cm(MARGIN_CM)
    sec.top_margin, sec.bottom_margin = Cm(1.78), Cm(1.78)
    sec.header_distance = sec.footer_distance = Cm(0.8)
    set_columns(sec, 1)  # título y autores a una columna; el cuerpo pasa a dos
    hp = sec.header.paragraphs[0]
    hp.text = ""
    r = hp.add_run("Universidad de los Andes · Departamento de Ingeniería de Sistemas y Computación\t"
                   "MINE-4210: Análisis con Deep Learning")
    r.font.size = Pt(8)
    r.font.color.rgb = RGBColor(0x52, 0x51, 0x4E)
    hp.paragraph_format.tab_stops.add_tab_stop(Cm(TEXT_W_CM), alignment=2)
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = fp.add_run()
    for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            fc = OxmlElement("w:fldChar")
            fc.set(qn("w:fldCharType"), tag)
            run._r.append(fc)
        else:
            it = OxmlElement("w:instrText")
            it.set(qn("xml:space"), "preserve")
            it.text = text
            run._r.append(it)
    run.font.size = Pt(9)


class Writer:
    def __init__(self):
        self.doc = Document()
        style_doc(self.doc)
        self.nfig = 0
        self.ntab = 0
        self.ncols = 1

    def columns(self, n: int) -> None:
        """Cambia el número de columnas desde este punto (salto de sección continuo)."""
        if n == self.ncols:
            return
        set_columns(self.doc.add_section(WD_SECTION.CONTINUOUS), n)
        self.ncols = n

    def _width(self, wide: bool) -> float:
        return TEXT_W_CM if (wide or self.ncols == 1) else COL_W_CM

    # párrafo con marcado mínimo: **negrita**, *cursiva*, [[resaltado]]
    def para(self, text: str, indent: bool = True, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=None, after=None,
             style=None):
        p = self.doc.add_paragraph(style=style)
        p.alignment = align
        if indent:
            p.paragraph_format.first_line_indent = Cm(0.36)
        if after is not None:
            p.paragraph_format.space_after = Pt(after)
        self._runs(p, text, size)
        return p

    def _runs(self, p, text, size=None):
        import re

        pend = re.escape(PENDING)
        tokens = re.split(rf"(\*\*[^*]+\*\*|\*[^*]+\*|\[\[[^\]]+\]\]|{pend})", text)
        for t in tokens:
            if not t:
                continue
            if t == PENDING:
                r = p.add_run(t); r.font.highlight_color = WD_COLOR_INDEX.YELLOW
            elif t.startswith("**"):
                r = p.add_run(t[2:-2]); r.bold = True
            elif t.startswith("[["):
                r = p.add_run(t[2:-2]); r.font.highlight_color = WD_COLOR_INDEX.YELLOW
            elif t.startswith("*"):
                r = p.add_run(t[1:-1]); r.italic = True
            else:
                r = p.add_run(t)
            if size:
                r.font.size = Pt(size)

    def bullets(self, items: list[str]):
        for it in items:
            p = self.doc.add_paragraph(style="List Bullet")
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.left_indent = Cm(0.9)
            p.paragraph_format.first_line_indent = Cm(-0.45)
            self._runs(p, it)

    def h1(self, text):
        self.doc.add_heading(text, level=1)

    def h2(self, text):
        self.doc.add_heading(text, level=2)

    def figure(self, name: str, caption: str, width_cm: float | None = None, wide: bool = False):
        """Figura con pie «Fig. n.» debajo (8 pt). wide=True la pone a todo el ancho de la página."""
        f = FIG / name
        if not f.exists():
            self.para(f"[Figura pendiente: {name}]", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER)
            return
        prev = self.ncols
        if wide:
            self.columns(1)
        self.nfig += 1
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(2)
        p.add_run().add_picture(str(f), width=Cm(min(width_cm or 99, self._width(wide))))
        c = self.doc.add_paragraph()
        c.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        c.paragraph_format.space_after = Pt(6)
        c.add_run(f"Fig. {self.nfig}. ").font.size = Pt(8)
        self._runs(c, caption, size=8)
        if wide:
            self.columns(prev)

    def table(self, header: list[str], rows: list[list[str]], caption: str, widths_cm: list[float],
              font=8, bold_first_col=False, left_cols=(0,), wide: bool = False):
        """Tabla IEEE: «TABLA I» y título en versalitas encima, solo líneas horizontales."""
        prev = self.ncols
        if wide:
            self.columns(1)
        avail = self._width(wide)
        scale = min(1.0, avail / sum(widths_cm))
        widths_cm = [w * scale for w in widths_cm]
        self.ntab += 1
        for text, before, after in ((f"Tabla {roman(self.ntab)}", 6, 0), (caption, 0, 3)):
            c = self.doc.add_paragraph()
            c.alignment = WD_ALIGN_PARAGRAPH.CENTER
            c.paragraph_format.keep_with_next = True
            c.paragraph_format.space_before = Pt(before)
            c.paragraph_format.space_after = Pt(after)
            self._runs(c, text, size=8)
            for run in c.runs:
                run.font.small_caps = True
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        set_cell_margins(t)
        line = {"val": "single", "sz": 6, "color": "000000"}
        thin = {"val": "single", "sz": 4, "color": "000000"}
        for i, row in enumerate([header] + rows):
            for j, val in enumerate(row):
                cell = t.rows[i].cells[j]
                cell.width = Cm(widths_cm[j])
                cell.text = ""
                p = cell.paragraphs[0]
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.first_line_indent = Cm(0)
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j in left_cols else WD_ALIGN_PARAGRAPH.CENTER
                self._runs(p, str(val), size=font)
                if i == 0 or (bold_first_col and j == 0):
                    for run in p.runs:
                        run.bold = True
                if i < len(rows):  # mantener la tabla completa en una página
                    p.paragraph_format.keep_with_next = True
                edges = {}
                if i == 0:
                    edges = {"top": line, "bottom": thin}
                if i == len(rows):
                    edges["bottom"] = line
                if edges:
                    set_cell_border(cell, **edges)
        sp = self.doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(2)
        if wide:
            self.columns(prev)

    def save(self):
        self.doc.save(OUT)
        return OUT


# ----------------------------------------------------------------------------- contenido

def build() -> Path:
    w = Writer()
    d = w.doc

    # números clave
    n_slices = int(R.eda["cortes"].sum()) if R.eda is not None else 181
    imax_lo = int(R.eda["max"].min()) if R.eda is not None else None
    imax_hi = int(R.eda["max"].max()) if R.eda is not None else None
    eff = R.effort
    if eff is not None:
        ops_total = int(eff["ops_manuales"].sum())
        sl_corr = int(eff["cortes_corregidos"].sum())
        sl_ref = int(eff["cortes_con_ASI"].sum())
        n_cases_corr = int((eff["ops_manuales"] > 0).sum())
        boxes = int(eff["cajas_prompt"].sum())
    else:
        ops_total = sl_corr = sl_ref = n_cases_corr = boxes = None
    med_d = agree_stat("medsam", "inicial", "dice")
    med_auto = agree_stat("medsam", "auto", "dice")
    sam_d = agree_stat("sam", "inicial", "dice")
    sam_auto = agree_stat("sam", "auto", "dice")
    d25 = cv_stat("2.5d", "post", "dice")
    d2 = cv_stat("2d", "post", "dice")
    d25raw = cv_stat("2.5d", "cruda", "dice")
    hd25 = cv_stat("2.5d", "post", "hd95_px")
    epochs_final = R.final_cfg["epochs"] if R.final_cfg else None

    def pct(a, b):
        return PENDING if a is None or not b else f"{100 * a / b:.0f} %".replace(".", ",")

    # frase de comparación 2D vs 2.5D que depende de los resultados reales
    cmp_disc = PENDING
    cmp_concl = PENDING
    abs_cmp = PENDING
    abs_prompt = ""
    sb0, sc0 = prompt_stat("sam", "box")[0], prompt_stat("sam", "center")[0]
    mb0, mc0 = prompt_stat("medsam", "box")[0], prompt_stat("medsam", "center")[0]
    if None not in (sb0, sc0, mb0, mc0) and sb0 > sc0 and mb0 > mc0:
        abs_prompt = ", y las cajas superaron claramente a un clic como indicación"
    if R.test is not None:
        tp = R.test[R.test.variante == "post"].iloc[0]
        better, diff, pval = int(tp.pacientes_25d_mejor), float(tp.dif_media), float(tp.p_valor)
        if pval >= 0.05:
            abs_cmp = "sin diferencia significativa entre las variantes 2D y 2.5D"
        else:
            abs_cmp = f"con ventaja de la variante {'2.5D' if diff > 0 else '2D'}"
        if diff > 0.01 and better >= 6:
            cmp_disc = ("La comparación pareada sugiere que el contexto entre cortes de la variante 2.5D ayuda a "
                        f"delimitar la articulación (mejor en {better} de 9 pacientes), aunque con nueve pacientes "
                        f"la evidencia estadística es limitada (p = {fmt(pval)}).")
            cmp_concl = "y la variante 2.5D superó a la 2D en la mayoría de los pacientes"
        elif diff < -0.01 and better <= 3:
            cmp_disc = ("Contra lo esperado, la variante 2D igualó o superó a la 2.5D (2.5D mejor solo en "
                        f"{better} de 9 pacientes; p = {fmt(pval)}): con cortes gruesos y pocos pacientes, el "
                        "contexto adicional no se tradujo en una mejora.")
            cmp_concl = "aunque el contexto 2.5D no mejoró a la variante 2D"
        else:
            sd25, sd2 = cv_stat("2.5d", "post", "dice")[1], cv_stat("2d", "post", "dice")[1]
            hd25_, hd2_ = cv_stat("2.5d", "post", "hd95_px")[0], cv_stat("2d", "post", "hd95_px")[0]
            nuance = ""
            if sd25 is not None and sd2 is not None and sd25 < sd2:
                nuance += (f" La 2.5D fue más estable entre pacientes (DE {fmt(sd25)} frente a {fmt(sd2)})")
                if hd25_ is not None and hd2_ is not None and hd2_ < hd25_:
                    nuance += (f", mientras que la 2D obtuvo una HD95 menor ({fmt(hd2_, 1)} frente a "
                               f"{fmt(hd25_, 1)} píxeles).")
                else:
                    nuance += "."
            cmp_disc = ("Las variantes 2D y 2.5D obtuvieron un desempeño similar (2.5D mejor en "
                        f"{better} de 9 pacientes; diferencia media {fmt(diff)}; p = {fmt(pval)}), por lo que con "
                        "nueve pacientes no puede afirmarse que el contexto entre cortes aporte una mejora."
                        + nuance)
            cmp_concl = "con un desempeño similar al de la variante 2D pero más estable entre pacientes" \
                if (sd25 is not None and sd2 is not None and sd25 < sd2) else \
                "con un desempeño similar al de la variante 2D"

    # --- título y autores
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run("Segmentación de la articulación sacroilíaca en resonancia magnética mediante anotación "
                  "asistida con MedSAM y una red U-Net 2.5D")
    r.font.size = Pt(24)  # título IEEE: 24 pt, sin negrita
    w.para("Cristian Felipe Ochoa Osorio, David Alejandro Abril Medina, Andrés Felipe Lamprea Lucero y "
           "Yefran David Céspedes Cortés", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, size=11, after=2)
    w.para("MINE-4210 Análisis con Deep Learning, Departamento de Ingeniería de Sistemas y Computación, "
           "Universidad de los Andes, Bogotá, Colombia", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, size=9,
           after=0)
    w.para("c.ochoao@uniandes.edu.co, d.abrilm@uniandes.edu.co, a.lampreal@uniandes.edu.co, "
           "y.cespedes@uniandes.edu.co", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, size=9, after=0)
    w.para("Diciembre de 2026", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, size=9, after=8)
    w.columns(2)

    # --- resumen (IEEE: en negrita, 9 pt, sin citas)
    abstract = (
        "La resonancia magnética (RM) de las articulaciones sacroilíacas (ASI) es la principal "
        "herramienta de imagen para identificar sacroileítis activa en la espondiloartritis axial, pero su "
        "lectura depende de la experiencia del observador y no existen conjuntos públicos con segmentaciones "
        "de la articulación. Este trabajo propone un flujo de dos etapas para segmentar automáticamente la región "
        "periarticular de la ASI con pocos datos. Primero, se generaron máscaras con modelos fundacionales "
        "guiados por cajas (*Segment Anything Model*, SAM, y su versión médica, MedSAM) sobre los nueve "
        "volúmenes de un conjunto público sin máscaras y se corrigieron "
        f"con un protocolo documentado y reproducible. Con {fmt(boxes, 0) if boxes else PENDING} cajas dibujadas en "
        "cortes clave, las máscaras iniciales de MedSAM alcanzaron un Dice de "
        f"{pm(*med_d)} frente a la referencia corregida (construida a partir de ellas), comparado con "
        f"{pm(*sam_d)} de SAM; fue necesario "
        f"corregir manualmente {fmt(sl_corr, 0) if sl_corr is not None else PENDING} de "
        f"{fmt(sl_ref, 0) if sl_ref is not None else PENDING} cortes ({pct(sl_corr, sl_ref)}){abs_prompt}. "
        "Segundo, con estas "
        "referencias se entrenó una U-Net con codificador ResNet18 preentrenado, que recibe tres cortes "
        "adyacentes (2.5D) y no requiere indicaciones del usuario. En validación cruzada de tres particiones a "
        f"nivel de paciente obtuvo un Dice de {pm(*d25)}, frente a {pm(*d2)} de la variante 2D, con una "
        f"distancia de Hausdorff al percentil 95 de {pm(*hd25, nd=1)} píxeles. El modelo se desplegó en una "
        "aplicación web (Gradio) que permite cargar un volumen, revisar la segmentación corte a corte y descargar "
        "la máscara. Los resultados muestran que la anotación asistida reduce el esfuerzo de construir referencias "
        f"y que una red compacta alcanza un desempeño moderado con solo nueve pacientes, {abs_cmp}, aunque la "
        "referencia no fue validada por un radiólogo y la generalización a otros equipos aún debe evaluarse."
    )
    for lead, text, after in (
            ("Resumen", abstract, 4),
            # IEEE: unas cuatro palabras o frases clave en orden alfabético, separadas por comas
            ("Índice de Términos", "articulación sacroilíaca, espondiloartritis axial, MedSAM, segmentación de "
             "imágenes médicas, U-Net 2.5D.", 6)):
        p = w.para("", indent=True, size=9, after=after)
        r = p.add_run(f"{lead}—")
        r.italic = True
        r.font.size = Pt(9)
        w._runs(p, text, size=9)
        for run in p.runs:
            run.bold = True

    # --- 1. introducción
    w.h1("I. Introducción")
    w.para("La espondiloartritis axial (EspAax) es una enfermedad inflamatoria crónica que afecta principalmente "
           "el esqueleto axial y se manifiesta con dolor lumbar de inicio temprano. Su diagnóstico suele retrasarse "
           "años, en parte porque los cambios radiográficos aparecen tarde. La RM de las ASI permite detectar la "
           "inflamación antes que la radiografía: según el grupo de trabajo de RM de la *Assessment of "
           "SpondyloArthritis international Society* (ASAS), el edema de médula ósea en el "
           "hueso subcondral es el hallazgo que define la sacroileítis activa [9]. Sin embargo, "
           "la interpretación de estas imágenes depende de la experiencia del lector, lo que dificulta construir "
           "análisis reproducibles y automatizados.")
    w.para("El aprendizaje profundo ha mostrado que es posible detectar cambios compatibles con EspAax directamente "
           "en la RM [2]. Un paso previo útil para muchos de estos análisis es delimitar la "
           "**región articular**: restringir el análisis a la línea articular y al hueso subcondral adyacente "
           "reduce la influencia de estructuras irrelevantes y permite cuantificar lesiones dentro de una región "
           "estandarizada. El obstáculo principal es la falta de datos anotados: el único conjunto público "
           "identificado con RM de ASI [4] contiene nueve volúmenes de pacientes con sacroileítis y "
           "ninguna máscara de segmentación, y anotar volúmenes completos a mano es costoso.")
    w.para("Este proyecto, desarrollado en colaboración con la Fundación Santa Fe de Bogotá (FSFB), aborda ambos "
           "problemas. Desde el punto de vista de negocio (impacto clínico) busca: (a) facilitar la delimitación "
           "de la ASI en RM; (b) reducir el esfuerzo de construir segmentaciones mediante anotación asistida; "
           "(c) generar una región de interés estandarizada para análisis posteriores de la sacroileítis; (d) "
           "evaluar la viabilidad del aprendizaje profundo con pocos datos anotados, y (e) entregar un "
           "procedimiento reproducible que la FSFB pueda evaluar en una cohorte independiente. El **objetivo "
           "técnico general** es evaluar un flujo de anotación asistida por modelos fundacionales y de "
           "segmentación automática con U-Net de la ASI en RM, en un escenario con pocos datos anotados. Los "
           "**objetivos específicos** son: (i) preparar los volúmenes de RM; (ii) generar máscaras iniciales con "
           "SAM y MedSAM, comparando cajas y puntos como indicación; (iii) corregirlas con un criterio definido y "
           "cuantificar la corrección necesaria; (iv) entrenar una U-Net 2D y una 2.5D con validación a nivel de "
           "paciente; (v) evaluar el desempeño con Dice como métrica principal y analizar su variabilidad entre "
           "particiones y el riesgo de sobreajuste; (vi) integrar todo en un pipeline reproducible y desplegar el "
           "modelo en una aplicación para un usuario final, y (vii) de forma opcional, evaluar el modelo en un "
           "grupo independiente de pacientes (cohorte) de la FSFB. El trabajo se limita a segmentar la estructura "
           "anatómica y no "
           "diagnostica la sacroileítis.")
    w.para("Las contribuciones son: un protocolo de anotación asistida reproducible, en el que cada corrección "
           "queda registrada y puede medirse; una comparación de SAM y MedSAM, guiados con cajas o con un clic, "
           "como asistentes de anotación para esta anatomía; una evaluación de la U-Net 2D frente a la 2.5D, con "
           "una ablación del preentrenamiento, usando particiones por paciente; y una aplicación web con el "
           "modelo, todo con código abierto.")

    # --- 2. estado del arte
    w.h1("II. Revisión del estado del arte")
    w.para("**Aprendizaje profundo en RM de ASI.** La mayoría de los trabajos se enfoca en la clasificación. "
           "Bressem et al. [2] entrenaron una red con cohortes multicéntricas para detectar cambios "
           "inflamatorios y estructurales indicativos de EspAax, con un área bajo la curva ROC (AUC) de 0,94 para "
           "cambios inflamatorios. La segmentación ha recibido menos atención: Li et al. [10] propusieron una "
           "2.5D-Attention U-Net, que combina rasgos convolucionales 2D y 3D, para segmentar metaplasia grasa en RM "
           "de ASI con datos de 706 pacientes de dos centros (validación cruzada de cuatro particiones en uno y 20 "
           "pacientes del otro como prueba externa), y obtuvieron un Dice de 81,86 ± 1,55 % en validación interna "
           "y 85,44 ± 6,09 % en la prueba externa. Además, con la asistencia del modelo el Dice de un residente de "
           "radiología pasó de 75,70 % a 82,87 %, lo que ilustra el valor de la segmentación asistida. En cambio, "
           "no hay datos públicos anotados que permitan reproducir estudios de este tipo.")
    w.para("**Modelos fundacionales para segmentación.** SAM (*Segment Anything Model*) [8] se "
           "entrenó con más de mil millones de máscaras de imágenes naturales y segmenta a partir de indicaciones "
           "(*prompts*) como puntos o cajas. MedSAM [11], su versión médica, lo ajustó con más de 1,5 "
           "millones de pares imagen-máscara "
           "médicos de diez modalidades. Mazurowski et al. [13] evaluaron SAM en 19 conjuntos médicos y "
           "encontraron un desempeño muy variable (intersección sobre la unión, IoU, entre 0,11 en RM de columna y 0,87 "
           "en radiografía de "
           "cadera), mejor con cajas que con puntos y peor en objetos de bordes ambiguos. Estos modelos son "
           "candidatos naturales para acelerar la anotación, pero sus salidas no pueden tomarse como referencia "
           "sin revisión humana, y su utilidad para la ASI no ha sido reportada.")
    w.para("**Aprendizaje con pocos datos.** La U-Net [16] se diseñó para aprovechar pocas "
           "imágenes anotadas mediante una arquitectura codificador-decodificador con conexiones de salto y "
           "aumento de datos. nnU-Net [7] mostró que una configuración estandarizada del "
           "preprocesamiento y el entrenamiento supera a muchos métodos especializados. Con muestras pequeñas, "
           "las particiones deben hacerse por paciente, porque los cortes de un mismo volumen están "
           "correlacionados, y conviene reportar la variabilidad entre particiones [12].")
    w.para("**Brecha.** No existe un flujo abierto que, partiendo de datos públicos sin máscaras, combine la "
           "anotación asistida por modelos fundacionales con una red de segmentación entrenada con pocos "
           "pacientes para la ASI, y que cuantifique el esfuerzo de corrección. Este trabajo busca cubrir esa "
           "brecha y dejar un procedimiento que pueda evaluarse después con la cohorte de la FSFB.")

    # --- 3. metodología
    w.h1("III. Metodología")
    w.para("Siguiendo el proceso de aprendizaje a partir de datos, el trabajo se organizó en cinco fases "
           "(Fig. 1): (1) entendimiento del problema y de los datos (secciones I y III-A); (2) preparación de los "
           "datos y construcción de la referencia mediante anotación asistida (III-B y III-C); (3) modelado (III-D); "
           "(4) evaluación (III-E y IV), y (5) despliegue (III-G y IV-C).")
    w.figure("fig_pipeline.png", "Fases del proceso de aprendizaje. Arriba, construcción de la referencia "
             "(anotación asistida); abajo, entrenamiento, evaluación y despliegue del modelo.", 16.0, wide=True)
    w.h2("A. Datos")
    w.para(f"Se usaron los nueve volúmenes de ASI del conjunto *Knee and sacroiliac joints MRI scans* [4] ("
           "licencia CC BY 4.0), descargados con un script que verifica el tamaño y el hash SHA-256 de cada "
           f"archivo. Cada volumen es un archivo .raw de 16 bits *big-endian* de 400 × 400 píxeles con 18 a 24 "
           f"cortes ({n_slices} cortes en total); la geometría se lee del nombre del archivo. La inspección visual "
           "mostró cortes coronales oblicuos con supresión grasa y líquido brillante (compatibles con una "
           "secuencia STIR, *short tau inversion recovery*, que el conjunto no declara), ordenados de anterior a "
           "posterior, y lesiones de edema "
           "óseo en varios pacientes. El conjunto no publica el "
           "espaciado de vóxel ni la orientación anatómica, por lo que las medidas se reportan en píxeles y "
           "«izquierda/derecha» se refiere a los lados de la imagen. La intensidad máxima varía entre "
           f"{fmt(imax_lo, 0) if imax_lo else PENDING} y {fmt(imax_hi, 0) if imax_hi else PENDING} según el volumen. "
           "Los principales retos fueron la falta de máscaras, el tamaño muy reducido de la muestra, la "
           "heterogeneidad de intensidades, las lesiones que alteran el aspecto de la articulación, los vasos que "
           "la cruzan en los cortes anteriores y la dificultad de identificar la línea articular en los cortes "
           "más posteriores.")
    w.h2("B. Preprocesamiento")
    w.para("Cada volumen se reconstruyó como un arreglo (cortes, alto, ancho), se recortó a los percentiles 0,5 y "
           "99,5 de su propia distribución de intensidades y se escaló a [0, 1]. También se exportó a NIfTI "
           "(formato estándar de imágenes médicas volumétricas) para revisarlo en visores y se generaron hojas de "
           "revisión con recortes ampliados de cada "
           "articulación y rejilla de coordenadas, que se usaron para ubicar las cajas y revisar las máscaras.")
    w.h2("C. Anotación asistida y protocolo de corrección")
    w.para("**Criterio de anotación.** Se segmentó la *región periarticular* de cada ASI: la línea articular y el "
           "hueso subcondral adyacente del sacro y del ilion, en los cortes donde la interfaz sacro-ilíaca es "
           "identificable. Se excluyeron partes blandas, vasos y vísceras, y las dos articulaciones se rotularon "
           "por separado.")
    w.para(f"**Máscaras iniciales.** Para cada articulación se dibujaron cajas en cuatro cortes clave "
           f"({fmt(boxes, 0) if boxes else PENDING} cajas en total) y se interpolaron linealmente en los cortes "
           "intermedios (103 cortes con indicación). Las mismas cajas se dieron a SAM y a MedSAM en su versión "
           "ViT-B (codificador *Vision Transformer* base), sin reentrenarlos, mediante la biblioteca *Transformers* "
           "[18], umbralizando la probabilidad en 0,5. Se verificó que el preprocesamiento "
           "coincidiera con el original de MedSAM: una de las versiones publicadas del modelo usa la normalización "
           "de ImageNet (el gran conjunto de imágenes naturales con que se preentrenan muchas redes) y pesos "
           "distintos, por lo que se usó la versión que reproduce el checkpoint oficial (escalado "
           "a [0, 1] e interpolación bicúbica). Para comparar tipos de indicación, en los mismos cortes se segmentó "
           "además con un solo clic, ubicado en el centro de la caja o en el punto de la referencia más alejado de "
           "su borde (clic «ideal», una cota optimista); con un clic se evaluaron los dos modos de salida del "
           "decodificador (máscara única o la de mayor IoU predicho entre tres candidatas) y se reporta el más "
           "favorable para cada modelo.")
    w.para("**Corrección.** Sobre las máscaras de MedSAM se aplicó primero un postprocesado automático (componente "
           "conexa más grande por corte y articulación, relleno de agujeros y eliminación de restos menores a 30 "
           "píxeles). Después se revisó cada corte y se corrigieron los casos que no cumplían el criterio con "
           "tres operaciones: repetir la indicación con una caja ajustada a la línea articular, borrar dentro de "
           "un polígono o vaciar el corte cuando la interfaz no era identificable. Cada operación quedó registrada "
           "en un archivo JSON que, aplicado a las máscaras iniciales, reproduce exactamente la referencia. Esto "
           "permite medir el esfuerzo (operaciones, cortes corregidos y vóxeles añadidos o eliminados) y el "
           "acuerdo de las máscaras iniciales con la referencia mediante el coeficiente de Dice (solapamiento, de 0 "
           "a 1) y la distancia de Hausdorff al percentil 95 (HD95, error de borde). La revisión visual y las "
           "correcciones se hicieron con apoyo de un asistente de inteligencia artificial (IA), sin validación de "
           "un radiólogo, por lo que la referencia debe entenderse como un *estándar de plata*." + review_sentence())
    w.h2("D. Modelo de segmentación")
    w.para("Se usó una U-Net (Fig. 2a) con codificador ResNet18 (red residual de 18 capas) [5] "
           "preentrenado en ImageNet, implementada con "
           "*segmentation_models_pytorch* [6] y decodificador ligero (canales 128-64-32-16-16, "
           "12,5 M parámetros). La variante **2.5D** recibe los cortes z−1, z y z+1 como canales, lo que aporta "
           "contexto entre cortes sin el costo de una red 3D; la variante **2D** recibe el corte z replicado en "
           "los tres canales, de modo que ambas difieren solo en el contexto. Por restricciones de cómputo (solo "
           "procesador central, CPU, sin unidad gráfica, GPU), las imágenes se redujeron a 256 × 256 y las "
           "predicciones se reescalaron a 400 × 400 para la "
           "evaluación. La función de pérdida combina entropía cruzada binaria y Dice suave [14] "
           "con pesos iguales: la primera estabiliza el inicio del entrenamiento y la segunda compensa el "
           "desbalance, ya que la articulación ocupa cerca del 1-2 % de cada corte. El aumento de datos "
           "[3] incluyó volteo horizontal, transformaciones afines (±10°, escala 0,9-1,1, "
           "traslación ±5 %), cambios de brillo, contraste y gamma, y ruido gaussiano. La Tabla I resume la "
           "configuración de entrenamiento.")
    w.figure("fig_model_deploy.png", "(a) U-Net 2.5D: tres cortes adyacentes forman los tres canales de entrada y "
             "la red predice la máscara del corte central. (b) Arquitectura de despliegue de la aplicación.", 15.0, wide=True)
    hp_rows = [
        ["Optimizador", "AdamW, tasa 5·10⁻⁴, decaimiento 10⁻⁴, lote 8"],
        ["Planificador", "ReduceLROnPlateau sobre Dice de validación (factor 0,5, paciencia 4)"],
        ["Épocas / parada temprana", "máx. 30; paciencia 8 sobre Dice de validación"],
        ["Postprocesado", "umbral 0,5 y conservación de las 2 componentes 3D mayores (≥ 200 vóxeles)"],
        ["Modelo desplegado", "ensamble (promedio de probabilidades) de los 3 modelos de la validación cruzada"],
    ]
    w.table(["Parámetro", "Valor"], hp_rows, "Configuración de entrenamiento.", [2.6, 6.2], left_cols=(0, 1))
    w.para("La paciencia de 8 épocas equivale al doble de la paciencia del planificador, de modo que el modelo "
           "tiene al menos una reducción de la tasa de aprendizaje antes de detenerse; se eligió así porque el "
           "Dice de validación se calcula sobre un solo paciente y fluctúa entre épocas. De hecho, durante el "
           "entrenamiento se observaron caídas bruscas y transitorias del Dice de validación (Fig. 5), por lo "
           "que en lugar de reentrenar un modelo final a ciegas con los nueve pacientes se desplegó el ensamble "
           "de los tres modelos de la validación cruzada, cada uno seleccionado por parada temprana, como hace "
           "nnU-Net [7].")
    w.h2("E. Validación y métricas")
    w.para("Se usó validación cruzada de tres particiones a nivel de paciente: en cada partición, tres pacientes "
           "se reservaron para prueba y, de los seis restantes, uno se usó para validación (parada temprana) y "
           "cinco para entrenamiento. Así, ningún corte de un paciente aparece a la vez en entrenamiento y prueba, "
           "y cada paciente se evalúa una vez con un modelo que no lo vio. Las particiones fueron idénticas para "
           "las variantes 2D y 2.5D, lo que permite una comparación pareada. Las métricas se calcularon por "
           "volumen a la resolución original [17]: Dice (métrica principal), intersección sobre "
           "la unión (IoU), sensibilidad, precisión y HD95 en píxeles (promedio de los cortes con ambas máscaras), "
           "además del Dice por articulación y la exactitud para decidir qué cortes contienen la articulación. Se "
           "reportan la media y la desviación estándar (DE) entre pacientes, un intervalo de confianza (IC) del "
           "95 % por *bootstrap* sobre pacientes y la media por partición; las diferencias entre variantes se "
           "contrastaron con la prueba de rangos con signo de Wilcoxon, con carácter exploratorio dado n = 9. Como "
           "ablación, se repitió la validación cruzada de la U-Net 2.5D sin el preentrenamiento en ImageNet, con "
           "las mismas particiones y el mismo presupuesto de épocas.")
    w.h2("F. Herramientas")
    w.para("Python 3.13, PyTorch 2.15 [15], Transformers 5.23, segmentation_models_pytorch 0.6, "
           "Albumentations 2.0, NumPy, SciPy, scikit-image, nibabel, matplotlib y Gradio 6 [1]. "
           "Todo se ejecutó en un portátil con CPU Intel Core Ultra 5 125H y 23 GB de RAM, sin GPU: MedSAM tardó "
           "entre 7 y 16 s por corte y cada época de entrenamiento entre 30 y 60 s.")
    w.h2("G. Despliegue")
    w.para("El ensamble se integró en una aplicación web con Gradio (Fig. 2b). El usuario carga un volumen "
           "(.raw del conjunto, NIfTI o una imagen 2D) o elige un ejemplo; el servidor normaliza el volumen, "
           "arma las entradas 2.5D, promedia las probabilidades de las tres U-Net, aplica el postprocesado y "
           "asigna cada componente a la articulación izquierda o derecha según su centroide. La interfaz, en "
           "español, pensada para un usuario clínico y con la paleta institucional de la FSFB, sigue tres pasos "
           "numerados (estudio, hallazgos y visor): resume los hallazgos en tarjetas (cortes con articulación, "
           "tamaño de cada lado y confianza media de la red con un semáforo alta/media/baja), muestra cada corte "
           "con la segmentación superpuesta (con control de opacidad) o con el mapa de probabilidad de la red, "
           "grafica el área segmentada por corte, advierte cuando la geometría del volumen no coincide con la de "
           "entrenamiento y permite descargar la máscara en NIfTI. Los pesos se guardan en media precisión (unos 25 MB por modelo) y la "
           "inferencia de un volumen de 20 cortes tarda unos 6 s en CPU, por lo que la aplicación funciona en un "
           "computador personal sin GPU: se ejecuta localmente con un solo comando (python app/app.py) o en un "
           "contenedor Docker, y se usa desde el navegador. La interfaz advierte "
           "que se trata de una herramienta académica y no de un dispositivo médico.")

    # --- 4. resultados
    w.h1("IV. Resultados")
    w.h2("A. Anotación asistida")
    rows = []
    for model, name in (("sam", "SAM"), ("medsam", "MedSAM")):
        for stage, sname in (("inicial", "inicial"), ("auto", "+ postproceso")):
            dd = agree_stat(model, stage, "dice")
            ii = agree_stat(model, stage, "iou")
            ss = agree_stat(model, stage, "sensibilidad")
            pp = agree_stat(model, stage, "precision")
            hh = agree_stat(model, stage, "hd95_px")
            rows.append([f"{name} {sname}", pm(*dd), pm(*ii), pm(*ss), pm(*pp), pm(*hh, nd=1)])
    # la tabla (a todo el ancho) va después del párrafo para que los títulos no queden sueltos antes del salto
    if eff is not None:
        corr_cases = ", ".join(c.replace("SIJ_", "P") for c in eff.loc[eff.ops_manuales > 0, "caso"])
        added = f"{int(eff['vox_anadidos'].sum()):,}".replace(",", ".")
        removed = f"{int(eff['vox_eliminados'].sum()):,}".replace(",", ".")
        w.para(f"MedSAM produjo bandas coherentes a lo largo de la articulación en la mayoría de los cortes y un "
               f"acuerdo con la referencia mucho mayor que SAM (Tabla {roman(w.ntab + 1)}). Con "
               f"{boxes} cajas se obtuvieron máscaras para 103 cortes; tras la revisión, {sl_ref} cortes quedaron "
               f"con articulación en la referencia. Se registraron {ops_total} operaciones manuales en {sl_corr} "
               f"cortes ({pct(sl_corr, sl_ref)}) de {n_cases_corr} pacientes ({corr_cases}); los demás no "
               f"requirieron corrección manual. Las correcciones añadieron {added} vóxeles y eliminaron "
               f"{removed} respecto de la salida postprocesada, es decir, la mayor parte del trabajo consistió "
               "en recortar regiones sobrantes. Los errores siguieron tres patrones: (i) cuando la articulación "
               "presentaba edema extenso, MedSAM rellenaba casi toda la caja e incluía hueso alejado de la línea "
               "articular (pacientes 3 y 7); (ii) la máscara invadía estructuras vecinas, como un vaso ilíaco "
               "que cruza la articulación en cortes anteriores (paciente 5) o tejido blando en el extremo superior "
               "(paciente 9); y (iii) en los cortes más posteriores del paciente 5 la interfaz no era identificable "
               "y esos cortes se excluyeron. SAM, con las mismas cajas, produjo máscaras más delgadas y "
               "fragmentadas que se adherían a lesiones brillantes o al ala ilíaca (Fig. 3).")
    else:
        w.para(f"{PENDING}: tabla de esfuerzo de corrección.")
    w.table(["Máscara", "Dice", "IoU", "Sensibilidad", "Precisión", "HD95 (px)"], rows,
            "Acuerdo de las máscaras iniciales con la referencia corregida (media ± DE de 9 volúmenes). "
            "Las mismas cajas se usaron para ambos modelos.", [3.6, 2.6, 2.6, 2.6, 2.6, 2.6], wide=True)
    sb, sc, si =(prompt_stat("sam", p)[0] for p in ("box", "center", "ideal"))
    mb, mc, mi = (prompt_stat("medsam", p)[0] for p in ("box", "center", "ideal"))
    n_js = None
    if None not in (sb, sc, si, mb, mc, mi):
        n_js = int(((R.prompt_cmp.modelo == "sam") & (R.prompt_cmp.prompt == "box")).sum())
        rows = [[name] + [pm(*prompt_stat(model, p)) for p in ("box", "center", "ideal")]
                for model, name in (("sam", "SAM"), ("medsam", "MedSAM"))]
        w.table(["Modelo", "Caja", "Un clic en el centro de la caja", "Un clic ideal"], rows,
                f"Dice por tipo de indicación en los mismos {n_js} pares articulación-corte (media ± DE entre "
                "pacientes). Para los clics se muestra el modo de salida más favorable de cada modelo.",
                [1.6, 2.4, 2.5, 2.3])
        if sb > max(sc, si) and mb > max(mc, mi):
            txt = (f"Las cajas superaron a un clic en ambos modelos (Tabla {roman(w.ntab)}). Con SAM, un clic en el centro "
                   f"de la caja bajó el Dice de {fmt(sb)} a {fmt(sc)}, e incluso el clic ideal se quedó en "
                   f"{fmt(si)}; ")
            if (mb - max(mc, mi)) > 2 * (sb - max(sc, si)):
                txt += (f"con MedSAM la caída fue mucho mayor ({fmt(mb)} con caja frente a {fmt(mc)} y {fmt(mi)} con "
                        "un clic), es decir, MedSAM solo funcionó bien guiado por cajas. ")
            else:
                txt += f"con MedSAM pasó de {fmt(mb)} con caja a {fmt(mc)} y {fmt(mi)} con un clic. "
            txt += ("Esto concuerda con lo reportado para SAM por Mazurowski et al. [13] y justifica el uso de "
                    "cajas en el flujo de anotación. La comparación dentro de MedSAM está sesgada a favor de la caja, "
                    "porque la referencia se construyó a partir de esas máscaras")
            txt += (", aunque ese sesgo no explica que con un clic MedSAM quede muy por debajo de SAM."
                    if max(mc, mi) < max(sc, si) - 0.1 else ".")
        else:
            txt = (f"La Tabla {roman(w.ntab)} compara los tipos de indicación: con SAM, caja {fmt(sb)}, clic central "
                   f"{fmt(sc)} y clic ideal {fmt(si)}; con MedSAM, {fmt(mb)}, {fmt(mc)} y {fmt(mi)}, "
                   "respectivamente (la referencia proviene de MedSAM con caja, lo que favorece esa combinación).")
        w.para(txt)
    w.figure("fig_annotation_examples.png", "Máscaras iniciales de SAM (naranja) y MedSAM (azul) con la misma caja "
             "(línea discontinua) y referencia corregida (aqua). Arriba (P3), MedSAM rellena la caja izquierda e "
             "incluye hueso sacro alejado de la línea articular, y la referencia se obtuvo con una caja ajustada; "
             "abajo (P6), la máscara inicial de MedSAM ya cumple el criterio.", 11.0)
    w.h2("B. Segmentación automática con U-Net")
    rows = []
    for mode, name in (("2d", "U-Net 2D"), ("2.5d", "U-Net 2.5D")):
        for var, vname in (("cruda", "sin postproceso"), ("post", "con postproceso")):
            vals = [pm(*cv_stat(mode, var, m)) for m in ("dice", "iou", "sensibilidad", "precision")]
            rows.append([f"{name} {vname}", *vals, pm(*cv_stat(mode, var, "hd95_px"), nd=1)])
    if R.abl is not None:
        rows.append(["U-Net 2.5D sin preentrenar, con postproceso (ablación)",
                     *[pm(*abl_stat(m)) for m in ("dice", "iou", "sensibilidad", "precision")],
                     pm(*abl_stat("hd95_px"), nd=1)])
    if R.cv is not None and R.test is not None:
        t = R.test[R.test.variante == "post"].iloc[0]
        fold = R.cv[R.cv.variante == "post"].groupby(["modo", "fold"])["dice"].mean().unstack(0)
        f25 = fold["2.5d"].values if "2.5d" in fold else []
        dl = cv_stat("2.5d", "post", "dice_L")
        dr = cv_stat("2.5d", "post", "dice_R")
        acc = cv_stat("2.5d", "post", "corte_acc")
        c_sens = cv_stat("2.5d", "post", "corte_sens")
        c_spec = cv_stat("2.5d", "post", "corte_espec")
        sens25, prec25 = cv_stat("2.5d", "post", "sensibilidad"), cv_stat("2.5d", "post", "precision")
        def ci_txt(name):
            lo, hi = ci_of(name)
            return PENDING if lo is None else f"IC 95 %: {fmt(lo)} a {fmt(hi)}"

        w.para(f"La Tabla {roman(w.ntab + 1)} resume el desempeño en prueba. La U-Net 2.5D con postproceso obtuvo un Dice "
               f"medio de {pm(*d25)} ({ci_txt('25d')}) y la 2D de {pm(*d2)} ({ci_txt('2d')}). La 2.5D fue mejor en "
               f"{int(t.pacientes_25d_mejor)} de 9 pacientes (Fig. 4), con una diferencia media de "
               f"{fmt(t.dif_media)} ({ci_txt('dif_25d_2d')}; Wilcoxon W = {fmt(t.wilcoxon_W, 1)}, "
               f"p = {fmt(t.p_valor)}). Por partición, "
               f"el Dice medio de la 2.5D fue {', '.join(fmt(v) for v in f25)}, lo que da una idea de la "
               f"variabilidad entre particiones. El postproceso cambió el Dice medio de {fmt(d25raw[0])} a "
               f"{fmt(d25[0])}. El Dice por articulación fue {pm(*dl)} (izquierda) y {pm(*dr)} (derecha). "
               f"La sensibilidad ({fmt(sens25[0])}) superó a la precisión ({fmt(prec25[0])}): a nivel de corte, la "
               f"red detectó la articulación en casi todos los cortes de la referencia (sensibilidad "
               f"{fmt(c_sens[0])}), pero también la marcó en cortes que la referencia excluye (especificidad "
               f"{pm(*c_spec)}), sobre todo en los extremos anterior y posterior, donde el criterio de anotación es "
               "más ambiguo." + pos_sentence() + " La Fig. 6 muestra los pacientes con mejor, mediano y peor Dice.")
        extra = []
        if R.abl is not None and R.abl_test is not None:
            a = R.abl_test.iloc[0]
            da = abl_stat()
            if a.dif_media > 0.01:
                extra.append(f"Sin el preentrenamiento en ImageNet, la U-Net 2.5D bajó a un Dice de {pm(*da)}: la "
                             f"versión preentrenada fue mejor en {int(a.pacientes_pre_mejor)} de 9 pacientes "
                             f"(diferencia media {fmt(a.dif_media)}, {ci_txt('dif_25d_25d_scratch')}; Wilcoxon "
                             f"p = {fmt(a.p_valor)}), lo que respalda el uso de transferencia de aprendizaje con tan "
                             "pocos pacientes.")
            elif a.dif_media < -0.01:
                extra.append(f"Sin el preentrenamiento en ImageNet, la U-Net 2.5D obtuvo un Dice de {pm(*da)}, "
                             f"superior al de la versión preentrenada (diferencia media {fmt(-a.dif_media)}; "
                             f"Wilcoxon p = {fmt(a.p_valor)}), por lo que el preentrenamiento no resultó "
                             "determinante en este conjunto.")
            else:
                extra.append(f"Sin el preentrenamiento en ImageNet, la U-Net 2.5D obtuvo un Dice similar "
                             f"({pm(*da)}; Wilcoxon p = {fmt(a.p_valor)}), por lo que el preentrenamiento no "
                             "resultó determinante en este conjunto.")
        if R.thr is not None:
            lo_t, hi_t = float(R.thr.dice_medio.min()), float(R.thr.dice_medio.max())
            stable = hi_t - lo_t < 0.05
            extra.append(f"Como análisis de sensibilidad (no usado para elegir el umbral), al variar el umbral de "
                         f"decisión entre 0,3 y 0,7 el Dice medio osciló entre {fmt(lo_t)} y {fmt(hi_t)}"
                         + (", de modo que el resultado no depende críticamente de ese parámetro." if stable
                            else ", lo que indica sensibilidad al umbral."))
        if extra:
            w.para(" ".join(extra))
    else:
        w.para(f"{PENDING}: resultados de la validación cruzada.")
    # tabla a todo el ancho después del texto, para no dejar el título de la subsección suelto
    w.table(["Modelo", "Dice", "IoU", "Sensibilidad", "Precisión", "HD95 (px)"], rows,
            "Desempeño en prueba (validación cruzada de 3 particiones por paciente; media ± DE de 9 pacientes, "
            "cada uno evaluado con el modelo que no lo vio).", [4.0, 2.5, 2.5, 2.5, 2.5, 2.5], wide=True)
    w.figure("fig_cv_dice.png", "Dice en prueba por paciente para la U-Net 2D (amarillo) y 2.5D (violeta); las "
             "líneas unen los resultados del mismo paciente.", 13.0)
    w.figure("fig_learning_curves.png", "Curvas de entrenamiento por partición: pérdida de entrenamiento y Dice "
             "de validación (el punto marca la época elegida por parada temprana).", 14.0)
    w.figure("fig_unet_examples.png", "Predicciones de la U-Net 2.5D (violeta) frente a la referencia (aqua) en "
             "los pacientes con mejor, mediano y peor Dice, en el corte con mayor área de referencia.", 15.0, wide=True)
    w.h2("C. Aplicación desplegada")
    # el párrafo va antes de la figura a todo el ancho para que el título no quede suelto antes del salto
    w.para("La Fig. 7 muestra la aplicación, que procesa un volumen de unos 20 cortes en unos 6 s en CPU y se "
           "ejecuta localmente o con Docker. El código completo, con la aplicación, los modelos y las instrucciones "
           "para reproducir cada etapa, está en https://github.com/YefranC/segmentacion-asi-rm.")
    w.figure("fig_app.png", "Aplicación web: (1) carga del estudio, (2) hallazgos en tarjetas con el semáforo de "
             "confianza de la red y (3) visor por corte con la segmentación superpuesta (azul claro: lado izquierdo, "
             "coral: lado derecho de la imagen), opción de mapa de probabilidad y área segmentada por corte.", 10.0,
             wide=True)

    # --- 4.4 cumplimiento de objetivos
    w.columns(1)  # título, frase y Tabla V a todo el ancho, para que no queden separados entre columnas
    w.h2("D. Cumplimiento de objetivos")
    lo25, _hi25 = ci_of("25d")
    folds_txt = PENDING
    if R.cv is not None:
        fd = R.cv[(R.cv.variante == "post") & (R.cv.modo == "2.5d")].groupby("fold")["dice"].mean()
        folds_txt = ", ".join(fmt(v) for v in fd.values)
    n_contours = n_js if n_js else (2 * sl_ref if sl_ref else None)
    inter = (boxes + ops_total) if (boxes is not None and ops_total is not None) else None
    obj_rows = [
        ["(i) Preparar los volúmenes", "Volúmenes leídos y verificados",
         f"9 de 9 ({n_slices} cortes); integridad verificada con SHA-256", "Cumplido"],
        ["(ii) Máscaras iniciales; cajas frente a puntos", "Dice inicial frente a la referencia",
         f"Con caja: MedSAM {fmt(med_d[0])}, SAM {fmt(sam_d[0])}; con un clic central: MedSAM {fmt(mc)}, "
         f"SAM {fmt(sc)}", "Cumplido"],
        ["(iii) Corregir y cuantificar la corrección; negocio (b)", "Cortes corregidos; interacciones del anotador",
         f"{pct(sl_corr, sl_ref)} de los cortes; {fmt(inter, 0) if inter else PENDING} interacciones ({boxes} cajas "
         f"y {ops_total} correcciones) frente a {fmt(n_contours, 0) if n_contours else PENDING} contornos manuales",
         "Cumplido"],
        ["(iv) U-Net 2D y 2.5D con validación por paciente", "Pacientes compartidos entre entrenamiento y prueba",
         "Ninguno (3 particiones por paciente)", "Cumplido"],
        ["(v) Evaluar el desempeño y su variabilidad", "Dice ± DE, IC 95 % y Dice por partición",
         f"U-Net 2.5D: {pm(*d25)} (IC 95 %: {fmt(lo25)} a {fmt(_hi25)}); por partición {folds_txt}", "Cumplido"],
        ["(vi) Pipeline reproducible y despliegue; negocio (e)", "Scripts ejecutables; aplicación para usuario final",
         "Scripts numerados y notebook ejecutados de principio a fin; app Gradio con ~6 s por volumen "
         "ejecutable localmente o con Docker", "Cumplido"],
        ["(vii) Validación externa FSFB (opcional)", "Métricas en una cohorte independiente",
         "No realizada: no se contó con la cohorte de la FSFB durante el semestre", "No realizado"],
    ]
    w.para(f"La Tabla {roman(w.ntab + 1)} contrasta los objetivos específicos planteados en la propuesta (Etapa 1) con "
           "los indicadores obtenidos.")
    w.table(["Objetivo", "Indicador", "Resultado", "Estado"], obj_rows,
            "Cumplimiento de los objetivos específicos.", [4.0, 3.6, 8.6, 1.9], font=8, left_cols=(0, 1, 2), wide=True)
    w.columns(2)

    # --- 5. discusión
    w.h1("V. Discusión")
    w.para("**Fortalezas.** El flujo produjo una referencia con poco esfuerzo humano: ocho cajas por volumen y "
           "correcciones concentradas en pocos cortes. Registrar cada corrección como una operación hace la "
           "referencia reproducible y auditable, y permite medir el aporte del asistente, algo que rara vez se "
           "reporta. La U-Net resultante no necesita indicaciones, es compacta y funciona en CPU, pese a "
           f"entrenarse con solo cinco pacientes por partición. {cmp_disc}")
    w.para("**Debilidades.** La referencia no fue validada por un radiólogo y proviene de MedSAM corregido; la "
           "U-Net aprende, por tanto, a reproducir ese estándar de plata y hereda sus sesgos, como el ancho "
           f"variable de la banda entre pacientes. El Dice obtenido ({fmt(d25[0])}) es inferior al de Li et al. "
           "[10] (0,82 a 0,85), aunque las tareas no son comparables: ese trabajo segmentó otra estructura "
           "(metaplasia grasa) con un conjunto mucho mayor de dos centros y anotación radiológica, mientras que aquí "
           "cada modelo se entrenó con cinco pacientes. Decidir en qué cortes empieza y termina la articulación es "
           "subjetivo en los extremos, y es justamente allí donde se concentran los falsos positivos de la red, lo "
           "que limita su precisión. Además, la comparación de SAM frente a MedSAM favorece a "
           "MedSAM, porque la referencia se construyó a partir de sus máscaras. Nueve volúmenes de un solo "
           "protocolo, todos con sacroileítis, no representan la variabilidad clínica; la falta de espaciado de "
           "vóxel impide reportar volúmenes en mm³; y la reducción a 256 × 256 suaviza los bordes. Los resultados "
           "deben leerse como una prueba de concepto y no como evidencia clínica.")
    w.para("**Lecciones aprendidas.** Hay que verificar el preprocesamiento de los modelos publicados por terceros "
           "antes de usarlos, porque dos versiones con el mismo nombre pueden comportarse distinto. El tamaño de "
           "la caja condiciona la salida de MedSAM: cuando la articulación es ambigua, el modelo tiende a "
           "rellenar la caja, y basta ajustarla para corregirlo."
           + (" La forma de indicar también importa: con un clic en lugar de una caja la calidad de las máscaras "
              "cae, sobre todo con MedSAM." if (mb is not None and mc is not None and mb - mc > 0.2) else "")
           + " Con pocos pacientes, las particiones por "
           "paciente y los resultados por partición evitan conclusiones optimistas, y trabajar solo con CPU "
           "obliga a priorizar modelos ligeros y resoluciones moderadas.")

    # --- 6. conclusiones
    w.h1("VI. Conclusiones y trabajo futuro")
    w.para("Se construyó un flujo completo y abierto para segmentar la región periarticular de la ASI en RM a "
           "partir de datos públicos sin máscaras. MedSAM, guiado con cajas, resultó un asistente de anotación "
           "útil: con pocas cajas produjo máscaras que en la mayoría de los cortes cumplían el criterio, y sus "
           "fallas siguieron "
           "patrones identificables y fáciles de corregir. Con las referencias corregidas, una U-Net 2.5D "
           f"compacta alcanzó un Dice de {fmt(d25[0])} en validación cruzada por paciente, sin necesitar "
           f"indicaciones del usuario ({cmp_concl}), y se desplegó en una aplicación web utilizable por un "
           "usuario final."
           + (f" Respecto de los objetivos de negocio, la anotación asistida redujo el trabajo a {inter} "
              f"interacciones frente a {n_contours} contornos manuales y dejó una región de interés estandarizada "
              "y un procedimiento reproducible, listos para evaluarse con la cohorte de la FSFB." if inter and n_contours
              else "")
           + " En la "
           "práctica, la región segmentada puede servir como paso previo para cuantificar edema óseo, apoyar "
           "esquemas de puntuación por cuadrantes o acelerar la anotación de nuevas cohortes.")
    w.para("Como trabajo futuro se propone: (i) que un radiólogo de la FSFB revise una muestra de las máscaras "
           "para estimar la calidad de la referencia; (ii) evaluar el modelo, sin reentrenarlo, en la cohorte "
           "independiente de la FSFB para medir su generalización a otros equipos y protocolos; (iii) ajustar "
           "MedSAM con las máscaras corregidas o usar modelos con propagación entre cortes para reducir aún más "
           "las indicaciones; (iv) comparar con nnU-Net y con resoluciones mayores usando GPU; y (v) añadir la "
           "detección de edema dentro de la región segmentada.")

    # --- referencias (estilo IEEE; la plantilla del curso pide ordenarlas alfabéticamente por autor, y las citas
    # del texto usan esta numeración: [1] Abid ... [18] Wolf)
    w.h1("Referencias")
    refs = [
        "A. Abid, A. Abdalla, A. Abid, D. Khan, A. Alfozan y J. Zou, “Gradio: Hassle-free sharing and testing of "
        "ML models in the wild,” *arXiv:1906.02569*, 2019.",
        "K. K. Bressem, L. C. Adams, F. Proft *et al.*, “Deep learning detects changes indicative of axial "
        "spondyloarthritis at MRI of sacroiliac joints,” *Radiology*, vol. 305, no. 3, pp. 655–665, 2022, "
        "doi: 10.1148/radiol.212526.",
        "A. Buslaev, V. I. Iglovikov, E. Khvedchenya, A. Parinov, M. Druzhinin y A. A. Kalinin, “Albumentations: "
        "Fast and flexible image augmentations,” *Information*, vol. 11, no. 2, p. 125, 2020, "
        "doi: 10.3390/info11020125.",
        "D. Gut, “Knee and sacroiliac joints MRI scans,” Mendeley Data, versión 1, 2022. [En línea]. "
        "Disponible: https://doi.org/10.17632/425fcppvkn.1",
        "K. He, X. Zhang, S. Ren y J. Sun, “Deep residual learning for image recognition,” en *Proc. IEEE Conf. "
        "Computer Vision and Pattern Recognition (CVPR)*, 2016, pp. 770–778.",
        "P. Iakubovskii, “Segmentation Models Pytorch,” GitHub, 2019. [En línea]. Disponible: "
        "https://github.com/qubvel-org/segmentation_models.pytorch",
        "F. Isensee, P. F. Jaeger, S. A. A. Kohl, J. Petersen y K. H. Maier-Hein, “nnU-Net: A self-configuring "
        "method for deep learning-based biomedical image segmentation,” *Nature Methods*, vol. 18, pp. 203–211, "
        "2021, doi: 10.1038/s41592-020-01008-z.",
        "A. Kirillov, E. Mintun, N. Ravi, H. Mao, C. Rolland, L. Gustafson *et al.*, “Segment anything,” en "
        "*Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV)*, 2023, pp. 4015–4026, "
        "doi: 10.1109/ICCV51070.2023.00371.",
        "R. G. W. Lambert, P. A. C. Bakker, D. van der Heijde *et al.*, “Defining active sacroiliitis on MRI for "
        "classification of axial spondyloarthritis: Update by the ASAS MRI working group,” *Annals of the "
        "Rheumatic Diseases*, vol. 75, no. 11, pp. 1958–1963, 2016, doi: 10.1136/annrheumdis-2015-208642.",
        "X. Li, Y. Lin, Z. Xie, Z. Lu, L. Song, Q. Ye *et al.*, “Automatic segmentation of fat metaplasia on "
        "sacroiliac joint MRI using deep learning,” *Insights into Imaging*, vol. 15, p. 93, 2024, "
        "doi: 10.1186/s13244-024-01659-y.",
        "J. Ma, Y. He, F. Li, L. Han, C. You y B. Wang, “Segment anything in medical images,” *Nature "
        "Communications*, vol. 15, p. 654, 2024, doi: 10.1038/s41467-024-44824-z.",
        "L. Maier-Hein, A. Reinke, P. Godau *et al.*, “Metrics reloaded: Recommendations for image analysis "
        "validation,” *Nature Methods*, vol. 21, pp. 195–212, 2024, doi: 10.1038/s41592-023-02151-z.",
        "M. A. Mazurowski, H. Dong, H. Gu, J. Yang, N. Konz y Y. Zhang, “Segment anything model for medical image "
        "analysis: An experimental study,” *Medical Image Analysis*, vol. 89, p. 102918, 2023, "
        "doi: 10.1016/j.media.2023.102918.",
        "F. Milletari, N. Navab y S.-A. Ahmadi, “V-Net: Fully convolutional neural networks for volumetric medical "
        "image segmentation,” en *Proc. 4th Int. Conf. 3D Vision (3DV)*, 2016, pp. 565–571, "
        "doi: 10.1109/3DV.2016.79.",
        "A. Paszke, S. Gross, F. Massa *et al.*, “PyTorch: An imperative style, high-performance deep learning "
        "library,” en *Advances in Neural Information Processing Systems 32*, 2019, pp. 8024–8035.",
        "O. Ronneberger, P. Fischer y T. Brox, “U-Net: Convolutional networks for biomedical image segmentation,” "
        "en *Medical Image Computing and Computer-Assisted Intervention (MICCAI)*, Springer, 2015, pp. 234–241, "
        "doi: 10.1007/978-3-319-24574-4_28.",
        "A. A. Taha y A. Hanbury, “Metrics for evaluating 3D medical image segmentation: Analysis, selection, and "
        "tool,” *BMC Medical Imaging*, vol. 15, p. 29, 2015, doi: 10.1186/s12880-015-0068-x.",
        "T. Wolf, L. Debut, V. Sanh *et al.*, “Transformers: State-of-the-art natural language processing,” en "
        "*Proc. 2020 Conf. Empirical Methods in Natural Language Processing: System Demonstrations*, 2020, "
        "pp. 38–45, doi: 10.18653/v1/2020.emnlp-demos.6.",
    ]
    for i, ref in enumerate(refs, 1):
        p = w.para(f"[{i}]\t{ref}", indent=False, size=8, after=1, align=WD_ALIGN_PARAGRAPH.LEFT)
        p.paragraph_format.left_indent = Cm(0.6)
        p.paragraph_format.first_line_indent = Cm(-0.6)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(0.6))

    return w.save()


if __name__ == "__main__":
    out = build()
    print(out)
