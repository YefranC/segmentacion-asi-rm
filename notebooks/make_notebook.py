"""Construye (y opcionalmente ejecuta) el notebook del proyecto: notebooks/Proyecto_SIJ.ipynb

El notebook se ejecuta con lo que trae el repositorio (máscaras, tablas, predicciones de la validación cruzada
y los tres volúmenes de ejemplo de la app). Si además están los datos descargados (data/volumes), los usa todos.

Uso:  python notebooks/make_notebook.py            # construye y ejecuta
      python notebooks/make_notebook.py --no-run   # solo construye
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
OUT = HERE / "Proyecto_SIJ.ipynb"

cells: list = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip()))


# ============================================================================================ portada
md("""
# Segmentación de la articulación sacroilíaca en RM con anotación asistida (MedSAM) y U-Net 2.5D
**MINE-4210 Análisis con Deep Learning — Universidad de los Andes — Grupo 09**
Cristian Ochoa · David Abril · Andrés Lamprea · Yefran Céspedes — en colaboración con la Fundación Santa Fe de Bogotá

**Problema.** La resonancia magnética (RM) de las articulaciones sacroilíacas (ASI) es clave para detectar la
sacroileítis, pero no hay datos públicos con la articulación delimitada. El único conjunto público trae 9 volúmenes
**sin máscaras**.

**Solución.** (1) Construir las máscaras con un modelo fundacional (MedSAM) guiado por cajas y corregirlas con un
registro reproducible; (2) entrenar una U-Net 2.5D que segmenta sin indicaciones; (3) desplegarla en una aplicación.

| Sección | Contenido |
|---|---|
| 1 | Datos: características y calidad |
| 2 | Anotación asistida: cajas, SAM frente a MedSAM, esfuerzo de corrección |
| 3 | Máscaras de referencia: tamaño y desbalance |
| 4 | Modelo: entrada 2.5D, aumento de datos, arquitectura y pérdida |
| 5 | Entrenamiento y validación cruzada por paciente |
| 6 | Resultados, con las métricas **recalculadas** desde las predicciones guardadas |
| 7 | Análisis adicionales: errores por posición, umbral, calibración, mapas de error y TTA |
| 8 | Modelo desplegado: la misma inferencia que usa la aplicación |
| 9 | Conclusiones, limitaciones y reproducibilidad |

**Cómo se ejecuta.** El notebook corre de principio a fin en un par de minutos en CPU con lo que trae el
repositorio: las máscaras, las tablas de resultados, las probabilidades de prueba de la validación cruzada y tres
volúmenes de ejemplo; si los datos están descargados (`scripts/01` y `02`), usa los nueve. No reentrena los modelos (en CPU la validación cruzada toma del orden de una hora por
variante); las celdas `RUN_*` permiten repetir los pasos costosos.
""")

code("""
import sys, json, re, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from IPython.display import Image, display

warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))
from sij.io import load_nifti, normalize_volume, read_raw_volume
from sij.prompts import load_prompts, boxes_for_case, interpolate_boxes, n_interactions
from sij.viz import montage
from sij.metrics import all_metrics, dice
from sij.train import postprocess, case_metrics

RUN_SAM = False        # True: vuelve a correr MedSAM sobre un corte de ejemplo (~15 s en CPU; descarga el modelo)
RUN_TRAINING = False   # True: repite la validación cruzada (lento en CPU; requiere los datos descargados)
TAB, FIG, DATA = ROOT / "results" / "tables", ROOT / "results" / "figures", ROOT / "data"
CASES = [f"SIJ_{i}" for i in range(1, 10)]
P = lambda c: c.replace("SIJ_", "P")                      # SIJ_3 -> P3 (paciente 3)
C = {"ref": "#1baf7a", "medsam": "#2a78d6", "sam": "#eb6834", "2.5d": "#6250d6", "2d": "#eda100", "gris": "#898781"}
plt.rcParams.update({"figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.6, "font.size": 9})


def load_norm(case):
    \"\"\"Volumen normalizado a [0, 1]. Usa data/volumes si existe; si no, los ejemplos de la app; si no, None.\"\"\"
    f = DATA / "volumes" / f"{case}.npz"
    if f.exists():
        return np.load(f)["norm"].astype("float32")
    ex = ROOT / "app" / "examples"
    if (ex / f"{case}.nii.gz").exists():
        return normalize_volume(load_nifti(ex / f"{case}.nii.gz")[0])
    raw = list(ex.glob(f"{case}_*_.raw")) + list((DATA / "raw").glob(f"{case}_*_.raw"))
    return normalize_volume(read_raw_volume(raw[0])[0]) if raw else None


def load_raw_intensities(case):
    \"\"\"Intensidades originales (sin normalizar) del volumen, si está disponible.\"\"\"
    f = DATA / "volumes" / f"{case}.npz"
    if f.exists():
        return np.load(f)["vol"]
    ex = ROOT / "app" / "examples"
    if (ex / f"{case}.nii.gz").exists():
        return load_nifti(ex / f"{case}.nii.gz")[0]
    raw = list(ex.glob(f"{case}_*_.raw")) + list((DATA / "raw").glob(f"{case}_*_.raw"))
    return read_raw_volume(raw[0])[0] if raw else None


VOLS = {c: v for c in CASES if (v := load_norm(c)) is not None}
REF = {c: np.load(DATA / "masks_ref" / f"{c}.npy") for c in CASES}          # 0 fondo, 1 izquierda, 2 derecha
print("raíz del proyecto:", ROOT)
print("volúmenes con imagen disponibles:", ", ".join(P(c) for c in VOLS),
      "(todos)" if len(VOLS) == 9 else "(ejemplos de la app; para los 9, ejecute scripts/01 y 02)")
""")

# ============================================================================================ 1. datos
md("""
## 1. Datos: características y calidad
Conjunto público *Knee and sacroiliac joints MRI scans* (Gut, 2022; Mendeley Data; CC BY 4.0). Se usan los
**9 volúmenes de articulación sacroilíaca**: archivos `.raw` de 16 bits *big-endian*, de 400 × 400 píxeles y 18 a 24
cortes; la geometría está codificada en el nombre (`SIJ_paciente_ancho_alto_cortes_2_.raw`).
`scripts/01_download_data.py` descarga y verifica cada archivo con SHA-256 y `scripts/02_prepare_volumes.py` los
normaliza y calcula las estadísticas de la tabla siguiente.
""")

code("""
eda = pd.read_csv(TAB / "eda_volumes.csv")
eda.insert(0, "paciente", eda.caso.map(P))
print(f"{len(eda)} volúmenes, {eda.cortes.sum()} cortes en total")
display(eda[["paciente", "cortes", "alto", "ancho", "max", "p50", "p99", "frac_ceros"]]
        .rename(columns={"max": "intensidad máx.", "p50": "mediana", "p99": "percentil 99", "frac_ceros": "fracción de fondo"})
        .style.format({"fracción de fondo": "{:.1%}", "mediana": "{:.0f}", "percentil 99": "{:.0f}"}).hide(axis="index"))

fig, ax = plt.subplots(1, 3, figsize=(12, 2.8))
ax[0].bar(eda.paciente, eda.cortes, color=C["2.5d"]); ax[0].set_title("Cortes por volumen")
ax[1].bar(eda.paciente, eda["max"], color=C["sam"], label="máximo")
ax[1].bar(eda.paciente, eda.p99, color=C["2d"], label="percentil 99"); ax[1].legend(frameon=False)
ax[1].set_title("Intensidad: sin calibrar entre volúmenes")
ax[2].bar(eda.paciente, 100 * eda.frac_ceros, color=C["gris"]); ax[2].set_title("Fondo (vóxeles en cero, %)")
plt.tight_layout()
""")

md("""
**Lectura.** La intensidad máxima va de unos 550 a unos 2900 según el volumen: las intensidades de RM no están
calibradas. Por eso cada volumen se normaliza con **sus propios percentiles** (0,5 y 99,5) antes de escalarlo a
[0, 1]. La celda siguiente muestra el efecto sobre los volúmenes disponibles.
""")

code("""
fig, ax = plt.subplots(1, 2, figsize=(11, 3))
for c in VOLS:
    raw = load_raw_intensities(c).astype("float32").ravel()
    ax[0].hist(raw[raw > 0], bins=120, histtype="step", density=True, label=P(c))
    ax[1].hist(VOLS[c].ravel()[VOLS[c].ravel() > 0], bins=120, histtype="step", density=True, label=P(c))
ax[0].set_title("Intensidades originales"); ax[0].set_xlabel("intensidad"); ax[0].legend(frameon=False)
ax[1].set_title("Tras normalizar por percentiles de cada volumen"); ax[1].set_xlabel("intensidad normalizada")
for a in ax: a.set_yticks([])
plt.tight_layout()
""")

code("""
ejemplo = "SIJ_6" if "SIJ_6" in VOLS else next(iter(VOLS))
v01 = VOLS[ejemplo]
montage(v01, slices=range(3, min(v01.shape[0], 17), 2), ncols=7, crop=(40, 100, 360, 330), panel_in=1.9,
        title=f"{P(ejemplo)}: cortes coronales oblicuos, de anterior a posterior");
""")

md("""
**Calidad de los datos.** El conjunto es pequeño y poco documentado, y eso condiciona todo el diseño:
- No trae **máscaras** ni **metadatos** (secuencia, equipo, espaciado de vóxel, orientación, datos demográficos): las
  medidas se reportan en píxeles e «izquierda/derecha» se refiere a los lados de la imagen.
- El aspecto es compatible con una secuencia **STIR** (grasa suprimida, líquido brillante), que el conjunto no declara.
- **Todos** los pacientes tienen sacroileítis: no hay articulaciones sanas.
- Varias articulaciones muestran **edema óseo** (zonas brillantes), que altera su aspecto y complica la anotación.
""")

# ============================================================================================ 2. anotación
md("""
## 2. Anotación asistida (SAM / MedSAM + corrección registrada)
**Criterio:** región periarticular de cada ASI = línea articular + hueso subcondral del sacro y del ilion, en los
cortes donde la interfaz sacro-ilíaca es identificable; izquierda y derecha por separado.

1. **Cajas**: se dibujan en 4 cortes clave por articulación (8 por volumen) y se **interpolan** en los intermedios.
2. **Máscaras iniciales**: SAM ViT-B y MedSAM ViT-B, sin reentrenar, con las mismas cajas.
3. **Corrección**: postprocesado automático + operaciones manuales **registradas** en `corrections.json`.
""")

code("""
prompts = load_prompts(DATA / "prompts" / "prompts.json")
spec = prompts[ejemplo]
boxes_z = boxes_for_case(spec)
print(f"{P(ejemplo)}: {n_interactions(spec)} cajas dibujadas -> cajas para {len(boxes_z)} cortes")

# interpolación: las coordenadas de la caja varían linealmente entre los cortes clave (puntos)
fig, ax = plt.subplots(1, 2, figsize=(11, 2.8), sharey=True)
for a, j in zip(ax, ("L", "R")):
    inter = interpolate_boxes(spec[j]); zs = sorted(inter)
    for k, (name, ls) in enumerate(zip(("x0", "y0", "x1", "y1"), ("-", "--", "-", "--"))):
        a.plot(zs, [inter[z][k] for z in zs], ls, color=C["medsam"] if k % 2 == 0 else C["sam"], label=name)
        a.plot([int(z) for z in spec[j]["key"]], [b[k] for b in spec[j]["key"].values()], "o", color="k", ms=4)
    a.set_title(f"Caja de la articulación {'izquierda' if j == 'L' else 'derecha'} (imagen)"); a.set_xlabel("corte")
ax[0].set_ylabel("coordenada (px)"); ax[0].legend(frameon=False, ncol=4)
plt.tight_layout()
""")

code("""
masks = {"MedSAM inicial": np.load(DATA / "masks_medsam" / f"{ejemplo}.npy") > 0,
         "referencia": REF[ejemplo] > 0, "SAM inicial": np.load(DATA / "masks_sam" / f"{ejemplo}.npy") > 0}
zs = sorted(boxes_z)
montage(v01, slices=zs[1::3][:4], masks=masks, boxes={z: list(b.values()) for z, b in boxes_z.items()},
        crop=(50, 120, 350, 320), ncols=4, panel_in=3);
""")

code("""
if RUN_SAM:
    from sij.samseg import PromptSegmenter
    seg_sam = PromptSegmenter("medsam")
    z0 = zs[len(zs) // 2]
    prob = seg_sam.predict(seg_sam.embed(v01[z0]), [boxes_z[z0][j] for j in boxes_z[z0]])
    print("píxeles segmentados por articulación:", (prob > 0.5).sum(axis=(1, 2)))
else:
    print("RUN_SAM=False: se usan las máscaras guardadas en data/masks_medsam/ y data/masks_sam/")
""")

md("""
### 2.1 ¿Qué tan buenas son las máscaras iniciales? (calculado aquí)
Se compara cada máscara inicial con la referencia corregida, por paciente, y se verifica que coincide con la tabla
que produjo el pipeline. **Advertencia:** la referencia se construyó corrigiendo las máscaras de MedSAM, lo que
favorece a MedSAM en esta comparación.
""")

code("""
rows = []
for c in CASES:
    r = REF[c] > 0
    for name in ("sam", "medsam"):
        m = np.load(DATA / f"masks_{name}" / f"{c}.npy") > 0
        rows.append({"paciente": P(c), "modelo": name, **all_metrics(m, r)})
agree = pd.DataFrame(rows)
resumen = agree.groupby("modelo")[["dice", "iou", "sensibilidad", "precision", "hd95_px"]].agg(["mean", "std"]).round(3)
display(resumen)

guardado = pd.read_csv(TAB / "annotation_agreement.csv")
guardado = guardado[guardado.etapa == "inicial"].groupby("modelo")["dice"].mean()
print("¿coincide con la tabla del pipeline?",
      {m: bool(abs(agree[agree.modelo == m].dice.mean() - guardado[m]) < 1e-6) for m in ("sam", "medsam")})

piv = agree.pivot(index="paciente", columns="modelo", values="dice")
fig, ax = plt.subplots(figsize=(8, 2.8)); x = np.arange(len(piv))
ax.bar(x - 0.2, piv["sam"], 0.4, color=C["sam"], label="SAM"); ax.bar(x + 0.2, piv["medsam"], 0.4, color=C["medsam"], label="MedSAM")
ax.set_xticks(x, piv.index); ax.set_ylabel("Dice frente a la referencia"); ax.set_ylim(0, 1.05)
ax.legend(frameon=False, ncol=2); ax.set_title("Máscaras iniciales con las mismas cajas"); plt.tight_layout()
""")

md("""
### 2.2 Esfuerzo de corrección
Cada corrección es una operación del registro (`reprompt`: nueva caja ajustada; `erase_poly`: borrar un polígono;
`clear`: vaciar un corte). Aplicar el registro a las máscaras de MedSAM reproduce exactamente la referencia.
""")

code("""
effort = pd.read_csv(TAB / "annotation_effort.csv"); effort.insert(0, "paciente", effort.caso.map(P))
corr = json.loads((DATA / "prompts" / "corrections.json").read_text(encoding="utf-8"))
tot = effort[["cajas_prompt", "ops_manuales", "cortes_corregidos", "cortes_con_ASI"]].sum()
print(f"{tot.cajas_prompt} cajas + {tot.ops_manuales} operaciones manuales; "
      f"{tot.cortes_corregidos} de {tot.cortes_con_ASI} cortes corregidos ({tot.cortes_corregidos / tot.cortes_con_ASI:.0%}); "
      f"{(effort.ops_manuales > 0).sum()} de 9 pacientes necesitaron correcciones")

ops = effort.set_index("paciente")[[c for c in effort if c.startswith("op_")]].rename(columns=lambda c: c[3:])
fig, ax = plt.subplots(1, 2, figsize=(11, 2.8))
ops.plot.bar(stacked=True, ax=ax[0], color=[C["medsam"], C["gris"], C["sam"]], width=0.7)
ax[0].set_title("Operaciones manuales por paciente y tipo"); ax[0].set_xlabel(""); ax[0].tick_params(axis="x", rotation=0)
ax[1].bar(effort.paciente, -effort.vox_eliminados, color=C["sam"], label="vóxeles eliminados")
ax[1].bar(effort.paciente, effort.vox_anadidos, color=C["ref"], label="vóxeles añadidos")
ax[1].set_title("Cambio respecto de la salida postprocesada"); ax[1].legend(frameon=False)
plt.tight_layout(); plt.show()
for c in CASES:
    if corr[c]["ops"]:
        print(f"{P(c)} ({len(corr[c]['ops'])} entradas en el registro): {corr[c]['notes'][:150]}...")
""")

md("""
### 2.3 Cajas frente a un clic
En los mismos cortes se segmentó con un solo clic: en el centro de la caja, o en el punto «ideal» de la referencia
(el más alejado de su borde, una cota optimista). Para los clics se muestra el modo de salida más favorable de cada
modelo (`scripts/04b_prompt_comparison.py`).
""")

code("""
pc = pd.read_csv(TAB / "prompt_comparison.csv")
per_case = pc.groupby(["modelo", "prompt", "caso"])["dice"].mean().reset_index()
best = {}
for model in ("sam", "medsam"):
    d = per_case[per_case.modelo == model]
    best[(model, "caja")] = d[d.prompt == "box"].dice
    for kind, lab in (("center", "clic en el centro"), ("ideal", "clic ideal")):
        opts = [d[d.prompt == f"{kind}_{m}"].dice for m in ("multi", "single")]
        best[(model, lab)] = max(opts, key=lambda s: s.mean())
tabla = pd.DataFrame({k: {"media": v.mean(), "DE": v.std(ddof=1)} for k, v in best.items()}).T.round(3)
display(tabla)
fig, ax = plt.subplots(figsize=(6.5, 2.8)); labs = ["caja", "clic en el centro", "clic ideal"]; x = np.arange(3)
for i, (model, name) in enumerate((("sam", "SAM"), ("medsam", "MedSAM"))):
    ax.bar(x + (i - 0.5) * 0.38, [best[(model, l)].mean() for l in labs], 0.38,
           yerr=[best[(model, l)].std(ddof=1) for l in labs], color=C[model], label=name, capsize=3)
ax.set_xticks(x, labs); ax.set_ylabel("Dice"); ax.set_ylim(0, 1.1); ax.legend(frameon=False, ncol=2); plt.tight_layout()
""")

md("""
**Lectura.** MedSAM con cajas produce máscaras muy cercanas a la referencia, pero con un clic su salida se degrada por
completo: se ajustó solo con cajas. SAM, entrenado con ambos tipos de indicación, cae poco. Esto justifica anotar
con **cajas**. Las fallas de MedSAM siguen tres patrones: rellena la caja cuando hay edema extenso (P3, P7), invade
vasos o tejido blando vecino (P5, P9) y no distingue la interfaz en los cortes más posteriores (P5).
La revisión se hizo con apoyo de un asistente de IA y **sin radiólogo**: la referencia es un *estándar de plata*.
""")

# ============================================================================================ 3. referencia
md("""
## 3. Máscaras de referencia: tamaño y desbalance
Antes de modelar conviene mirar qué se va a aprender: cuánto ocupa la articulación y cómo cambia de un corte a otro.
""")

code("""
rows = []
for c in CASES:
    lab = REF[c]; con = (lab > 0).any(axis=(1, 2))
    rows.append({"paciente": P(c), "cortes": lab.shape[0], "cortes con ASI": int(con.sum()),
                 "primer corte": int(np.argmax(con)) + 1, "último corte": int(len(con) - np.argmax(con[::-1])),
                 "% del volumen": 100 * (lab > 0).mean(), "% en cortes con ASI": 100 * (lab[con] > 0).mean(),
                 "izquierda / derecha": (lab == 1).sum() / max((lab == 2).sum(), 1)})
ref_stats = pd.DataFrame(rows)
display(ref_stats.style.format({"% del volumen": "{:.2f}", "% en cortes con ASI": "{:.2f}", "izquierda / derecha": "{:.2f}"}).hide(axis="index"))
print(f"La articulación ocupa en promedio el {ref_stats['% del volumen'].mean():.1f} % de los vóxeles "
      f"({ref_stats['% en cortes con ASI'].mean():.1f} % en los cortes donde aparece): clases muy desbalanceadas.")

fig, ax = plt.subplots(figsize=(8, 2.8))
for c in CASES:
    a = (REF[c] > 0).sum(axis=(1, 2)); ax.plot(np.linspace(0, 1, len(a)), a, label=P(c))
ax.set_xlabel("posición del corte en el volumen (0 = anterior, 1 = posterior)"); ax.set_ylabel("área de referencia (px)")
ax.legend(frameon=False, ncol=3, fontsize=7); ax.set_title("La articulación ocupa solo el tramo central de cada volumen")
plt.tight_layout()
""")

md("""
**Lectura.** La articulación ocupa cerca del 1-2 % de cada corte y solo aparece en la mitad central del volumen.
De aquí salen dos decisiones: una **pérdida que compense el desbalance** (BCE + Dice) y una evaluación que mire no
solo el solapamiento sino también **en qué cortes** se predice la articulación.
""")

# ============================================================================================ 4. modelo
md("""
## 4. Modelo: U-Net 2D frente a 2.5D
- U-Net con codificador **ResNet18 preentrenado en ImageNet** (`segmentation_models_pytorch`) y decodificador ligero.
- **2.5D**: cortes z−1, z, z+1 como 3 canales; **2D**: el corte z replicado en 3 canales (solo cambia el contexto).
- Entrada reducida a 256 × 256 (solo CPU); la evaluación se hace a la resolución original (400 × 400).
""")

code("""
import torch
from sij.data import stack_slices, resize_img, resize_mask, train_transform, predict_volume
from sij.model import build_unet, DiceBCELoss

z = int(np.argmax((REF[ejemplo] > 0).sum(axis=(1, 2))))
x25 = resize_img(stack_slices(v01, z, "2.5d"), 256); y = resize_mask(REF[ejemplo][z] > 0, 256)
fig, ax = plt.subplots(1, 4, figsize=(11, 2.9))
for i, t in enumerate(["canal 1: corte z−1", "canal 2: corte z", "canal 3: corte z+1"]):
    ax[i].imshow(x25[..., i], cmap="gray"); ax[i].set_title(t)
ax[3].imshow(y, cmap="gray"); ax[3].set_title("máscara del corte z")
for a in ax: a.axis("off"); a.grid(False)
plt.suptitle(f"Entrada 2.5D ({P(ejemplo)}, corte {z + 1})", y=1.02); plt.tight_layout()
""")

code("""
# Aumento de datos: la misma muestra con seis transformaciones aleatorias (volteo, afín, brillo/contraste/gamma, ruido)
import random, albumentations as A
tf = train_transform(); random.seed(3); np.random.seed(3)
fig, ax = plt.subplots(1, 6, figsize=(13, 2.4))
for a in ax:
    out = tf(image=x25, mask=y)
    a.imshow(out["image"][..., 1], cmap="gray"); a.contour(out["mask"], levels=[0.5], colors=[C["ref"]], linewidths=1)
    a.axis("off"); a.grid(False)
plt.suptitle("Aumento de datos (contorno = máscara transformada)", y=1.03); plt.tight_layout()
""")

code("""
net = build_unet("resnet18", pretrained=False)   # solo para contar parámetros; los pesos entrenados se usan en la sección 8
n_par = lambda m: sum(p.numel() for p in m.parameters()) / 1e6
print(f"parámetros: {n_par(net):.1f} M  (codificador {n_par(net.encoder):.1f} M, decodificador {n_par(net.decoder):.2f} M)")
with torch.no_grad():
    out = net(torch.from_numpy(x25.transpose(2, 0, 1))[None])
print("entrada", (1, 3, 256, 256), "-> salida", tuple(out.shape), "(un mapa de logits por corte)")

# Por qué BCE + Dice: con un 1,5 % de píxeles positivos, predecir «todo fondo» da una BCE baja pero un Dice pésimo
t = torch.zeros(1, 1, 256, 256); t[..., 100:131, 100:131] = 1
loss = DiceBCELoss(); bce = torch.nn.functional.binary_cross_entropy_with_logits
vacio, bueno = torch.full_like(t, -6.0), (t * 12 - 6)
print(f"positivos: {t.mean():.1%} | predicción vacía: BCE {bce(vacio, t):.3f}, BCE+Dice {loss(vacio, t):.3f} "
      f"| predicción correcta: BCE {bce(bueno, t):.3f}, BCE+Dice {loss(bueno, t):.3f}")
""")

md("""
**Lectura.** La red es compacta (unos 12,5 M de parámetros, casi todos en el codificador preentrenado). El ejemplo
de la pérdida muestra el problema del desbalance: una predicción vacía tiene una entropía cruzada (BCE) muy baja
porque acierta en casi todos los píxeles; el término Dice la penaliza con fuerza.

**Hiperparámetros.** AdamW (tasa 5·10⁻⁴, decaimiento 10⁻⁴), lote 8, *ReduceLROnPlateau* y parada temprana (paciencia 8)
sobre el Dice de validación. Con nueve pacientes no se hizo una búsqueda sistemática de hiperparámetros (sesgaría la
estimación del desempeño): se fijaron de antemano y lo que se evaluó de forma experimental fueron las decisiones de
diseño —2D frente a 2.5D y con o sin preentrenamiento—, en las mismas particiones.
""")

# ============================================================================================ 5. entrenamiento
md("""
## 5. Entrenamiento y validación cruzada por paciente
Tres particiones: en cada una, 3 pacientes de **prueba**; de los 6 restantes, 1 de **validación** (parada temprana) y
5 de **entrenamiento**. Ningún paciente aparece a la vez en entrenamiento y prueba, y las particiones son las mismas
para 2D y 2.5D (comparación pareada).
""")

code("""
if RUN_TRAINING:
    import subprocess
    for mode in ("2.5d", "2d"):
        subprocess.run([sys.executable, str(ROOT / "scripts" / "05_train_cv.py"), "--mode", mode,
                        "--epochs", "30", "--patience", "8"], check=True)

folds = json.loads((ROOT / "results" / "cv" / "25d" / "folds.json").read_text())
FOLD_OF = {c: k for k, f in enumerate(folds) for c in f}
filas = []
for k, test in enumerate(folds):
    log = (ROOT / "results" / "cv" / "25d" / f"fold{k}.log").read_text(encoding="utf-8").splitlines()[0]
    part = {key: re.findall(r"SIJ_\d+", txt) for key, txt in re.findall(r"(train|val|test)=\[(.*?)\]", log)}
    filas.append({"partición": k + 1, **{n: ", ".join(P(c) for c in sorted(part[key], key=lambda c: int(c[4:])))
                                          for n, key in (("entrenamiento", "train"), ("validación", "val"), ("prueba", "test"))}})
display(pd.DataFrame(filas).style.hide(axis="index"))
todos = [set(f) for f in folds]
print("cada paciente se usa para prueba exactamente una vez:", sorted(set().union(*todos)) == sorted(CASES) and sum(map(len, todos)) == 9)
""")

code("""
fig, ax = plt.subplots(2, 2, figsize=(11, 5), sharex=True)
mejores = {}
for row, (tag, name) in enumerate((("2d", "U-Net 2D"), ("25d", "U-Net 2.5D"))):
    for k in range(3):
        h = pd.read_csv(ROOT / "results" / "cv" / tag / f"fold{k}" / "history.csv")
        col = C["2d" if tag == "2d" else "2.5d"]; ls = ["-", "--", ":"][k]
        ax[row, 0].plot(h.epoch, h.train_loss, ls, color=col, label=f"partición {k + 1}")
        ax[row, 1].plot(h.epoch, h.val_dice, ls, color=col)
        b = h.loc[h.val_dice.idxmax()]; ax[row, 1].plot(b.epoch, b.val_dice, "o", color=col)
        mejores[(name, f"partición {k + 1}")] = {"mejor época": int(b.epoch), "épocas entrenadas": int(h.epoch.max()),
                                                 "Dice de validación": round(b.val_dice, 3)}
    ax[row, 0].set_title(f"{name}: pérdida de entrenamiento"); ax[row, 0].legend(frameon=False)
    ax[row, 1].set_title(f"{name}: Dice de validación (punto = época elegida)")
for a in ax[1]: a.set_xlabel("época")
plt.tight_layout(); plt.show()
display(pd.DataFrame(mejores).T.astype({"mejor época": int, "épocas entrenadas": int}))
""")

md("""
**Lectura.** La pérdida de entrenamiento baja de forma sostenida, pero el Dice de validación —medido en **un solo
paciente**— fluctúa y tiene caídas bruscas y transitorias. Por eso la mejor época cambia mucho de una partición a
otra, se usa parada temprana con paciencia y, para el despliegue, se prefiere el **ensamble** de los tres modelos a
reentrenar un modelo final sin validación.
""")

# ============================================================================================ 6. resultados
md("""
## 6. Resultados en prueba
Cada paciente se evalúa con el modelo de la partición que **no lo vio**. Se reportan media ± DE entre pacientes.
""")

code("""
cv = pd.concat([pd.read_csv(f) for f in sorted(TAB.glob("cv_*_per_case.csv"))], ignore_index=True)
cv["paciente"] = cv.caso.map(P)
nombres = {"2d": "U-Net 2D", "25d": "U-Net 2.5D", "25d_scratch": "U-Net 2.5D sin ImageNet (ablación)"}
post = cv[cv.variante == "post"]
tabla = post.groupby("tag")[["dice", "iou", "sensibilidad", "precision", "hd95_px", "corte_espec"]].agg(["mean", "std"]).round(3)
tabla.index = tabla.index.map(nombres); display(tabla)
display(post.pivot_table(index="paciente", columns="tag", values="dice").rename(columns=nombres).round(3))
""")

md("""
### 6.1 Comprobación: las métricas se reproducen desde las predicciones guardadas
El repositorio guarda las probabilidades de prueba de la U-Net 2.5D (`results/cv/25d/pred_*.npz`). Aquí se
**recalculan** las métricas a partir de ellas y de las máscaras de referencia, y se comparan con la tabla.
""")

code("""
PROB = {c: np.load(ROOT / "results" / "cv" / "25d" / f"pred_{c}.npz")["prob"].astype("float32") for c in CASES}
PRED = {c: postprocess(PROB[c]) for c in CASES}                  # umbral 0,5 + 2 componentes 3D mayores
recalc = pd.DataFrame([{"caso": c, **case_metrics(PRED[c], REF[c])} for c in CASES]).set_index("caso")
guard = post[post.tag == "25d"].set_index("caso")
dif = (recalc[["dice", "iou", "sensibilidad", "precision", "hd95_px"]] - guard[["dice", "iou", "sensibilidad", "precision", "hd95_px"]]).abs().max()
print("diferencia máxima entre lo recalculado y la tabla:"); print(dif.round(6).to_string())
print(f"\\nDice 2.5D recalculado: {recalc.dice.mean():.3f} ± {recalc.dice.std(ddof=1):.3f}")
""")

md("""
### 6.2 Incertidumbre y comparaciones pareadas (calculado aquí)
Con n = 9 pacientes la incertidumbre es grande, así que además de la media se calcula un intervalo de confianza del
95 % por *bootstrap* (remuestreando pacientes) y una prueba de Wilcoxon pareada, de carácter exploratorio.
""")

code("""
def boot_ci(x, n=10000, seed=0):
    rng = np.random.default_rng(seed); x = np.asarray(x, float)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return np.percentile(m, [2.5, 97.5])

d = post.pivot_table(index="caso", columns="tag", values="dice").loc[CASES]
filas = []
for tag in ("2d", "25d", "25d_scratch"):
    lo, hi = boot_ci(d[tag]); filas.append({"comparación": nombres[tag], "media": d[tag].mean(), "IC 95 % inf.": lo, "IC 95 % sup.": hi})
for a, b, lab in (("25d", "2d", "2.5D − 2D"), ("25d", "25d_scratch", "con ImageNet − sin ImageNet")):
    diff = d[a] - d[b]; lo, hi = boot_ci(diff); w = stats.wilcoxon(d[a], d[b])
    filas.append({"comparación": f"diferencia {lab}", "media": diff.mean(), "IC 95 % inf.": lo, "IC 95 % sup.": hi,
                  "pacientes a favor": f"{int((diff > 0).sum())} de 9", "Wilcoxon p": w.pvalue})
display(pd.DataFrame(filas).round(4).fillna("").style.hide(axis="index"))

fig, ax = plt.subplots(1, 2, figsize=(11, 3))
for a, (x0, x1, c0, c1, t) in zip(ax, (("2d", "25d", C["2d"], C["2.5d"], "2D frente a 2.5D"),
                                       ("25d_scratch", "25d", C["gris"], C["2.5d"], "Sin frente a con preentrenamiento"))):
    for c in CASES:
        a.plot([0, 1], [d.loc[c, x0], d.loc[c, x1]], color="#c3c2b7", lw=1, zorder=1)
        a.text(1.04, d.loc[c, x1], P(c), fontsize=7, va="center")
    a.scatter([0] * 9, d[x0], color=c0, zorder=2); a.scatter([1] * 9, d[x1], color=c1, zorder=2)
    a.set_xticks([0, 1], [nombres[x0].replace(" (ablación)", ""), nombres[x1]]); a.set_xlim(-0.3, 1.4)
    a.set_ylabel("Dice en prueba"); a.set_title(t)
plt.tight_layout()
""")

md("""
**Lectura.** La 2.5D y la 2D rinden igual en promedio (el intervalo de la diferencia incluye el cero): con nueve
pacientes no puede afirmarse que el contexto entre cortes ayude, aunque la 2.5D es más estable entre pacientes. En
cambio, el **preentrenamiento en ImageNet** sí importa: sin él el Dice cae en 8 de los 9 pacientes.
""")

# ============================================================================================ 7. análisis adicionales
md("""
## 7. Análisis adicionales
Cinco análisis que van más allá de la tabla de resultados y explican **dónde y por qué** falla el modelo. Todos se
calculan aquí a partir de las probabilidades de prueba guardadas (cada paciente con el modelo que no lo vio).

### 7.1 ¿En qué cortes se equivoca? Error según la posición
""")

code("""
filas, fuera = [], []
for c in CASES:
    ref, pred = REF[c] > 0, PRED[c]
    con = np.nonzero(ref.any(axis=(1, 2)))[0]; z0, z1 = con.min(), con.max()
    for z in range(ref.shape[0]):
        if z0 <= z <= z1:
            filas.append({"caso": c, "pos": (z - z0) / max(z1 - z0, 1), "dice": dice(pred[z], ref[z])})
        else:
            fuera.append({"caso": c, "lado": "anterior" if z < z0 else "posterior", "vox": int(pred[z].sum())})
ps, fu = pd.DataFrame(filas), pd.DataFrame(fuera)
ps["tercio"] = pd.cut(ps.pos, [-0.01, 1 / 3, 2 / 3, 1.01], labels=["anterior", "medio", "posterior"])
display(ps.groupby("tercio", observed=True).dice.agg(cortes="size", media="mean", mediana="median").round(3))
miles = lambda v: f"{int(v):,}".replace(",", ".")
por_lado = fu.groupby("lado").vox.sum()
print(f"cortes sin articulación en la referencia: {len(fu)}; en {int((fu.vox > 0).sum())} de ellos la red predijo algo "
      f"({miles(fu.vox.sum())} vóxeles en total: {miles(por_lado.get('anterior', 0))} antes del primer corte y "
      f"{miles(por_lado.get('posterior', 0))} después del último)")

fig, ax = plt.subplots(1, 2, figsize=(11, 3))
ax[0].scatter(ps.pos, ps.dice, s=12, color=C["2.5d"], alpha=0.5)
b = ps.groupby(pd.cut(ps.pos, np.linspace(0, 1, 7), include_lowest=True), observed=True).dice.mean()
ax[0].plot([i.mid for i in b.index], b.values, "-o", color="k", ms=4, label="media por tramo")
ax[0].set_xlabel("posición dentro de la articulación (0 = primer corte, 1 = último)"); ax[0].set_ylabel("Dice del corte")
ax[0].set_title("El error se concentra en los extremos"); ax[0].legend(frameon=False)
porc = fu.groupby("caso").vox.sum().reindex(CASES).fillna(0)
ax[1].bar([P(c) for c in CASES], porc / [PRED[c].sum() for c in CASES] * 100, color=C["sam"])
ax[1].set_ylabel("% de lo predicho que cae en cortes sin articulación"); ax[1].set_title("«Cortes de más» por paciente")
plt.tight_layout()
""")

md("""
**Lectura.** En el tercio medio de la articulación el Dice por corte es claramente mayor que en los extremos, y una
parte apreciable de lo que predice la red cae en cortes que la referencia excluye. El modelo **localiza** la
articulación, pero no decide bien **dónde empieza y dónde termina**, que es justo donde el criterio de anotación es
más subjetivo.

### 7.2 ¿Depende el resultado del umbral de decisión?
El umbral se fijó en 0,5 antes de ver los resultados de prueba. Este análisis **no se usa para elegirlo**: solo
comprueba que la conclusión no cambie si fuera otro.
""")

code("""
ths = np.round(np.arange(0.1, 0.91, 0.1), 1)
curva = pd.DataFrame({t: {c: dice(postprocess(PROB[c], thr=t), REF[c] > 0) for c in CASES} for t in ths})
fig, ax = plt.subplots(figsize=(6.5, 2.8))
for c in CASES: ax.plot(ths, curva.loc[c], color="#c3c2b7", lw=1)
ax.errorbar(ths, curva.mean(), yerr=curva.std(ddof=1), color=C["2.5d"], marker="o", capsize=3, label="media ± DE (9 pacientes)")
ax.axvline(0.5, color="k", ls=":", lw=1); ax.set_xlabel("umbral de decisión"); ax.set_ylabel("Dice"); ax.legend(frameon=False)
plt.tight_layout()
print("Dice medio por umbral:", curva.mean().round(3).to_dict())
""")

md("""
### 7.3 ¿Se puede confiar en la probabilidad? Calibración
La aplicación muestra una «confianza» (la probabilidad media dentro de la región). Para saber cuánto vale, se compara
la probabilidad que da la red con la frecuencia real con que acierta: si está bien calibrada, de los píxeles a los
que asigna 0,8, el 80 % debería pertenecer a la articulación.
""")

code("""
p_all = np.concatenate([PROB[c].ravel() for c in CASES]); y_all = np.concatenate([(REF[c] > 0).ravel() for c in CASES])
bins = np.linspace(0, 1, 11); idx = np.clip(np.digitize(p_all, bins) - 1, 0, 9)
n = np.bincount(idx, minlength=10); conf = np.bincount(idx, p_all, 10) / np.maximum(n, 1); acc = np.bincount(idx, y_all, 10) / np.maximum(n, 1)
ece = float((n / n.sum() * np.abs(acc - conf)).sum())
fg = p_all > 0.05                                           # sin el fondo evidente, que domina el promedio
n2 = np.bincount(idx[fg], minlength=10); ece_fg = float((n2 / n2.sum() * np.abs(acc - conf)).sum())
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
ax[0].plot([0, 1], [0, 1], ":", color="k", lw=1, label="calibración perfecta")
ax[0].plot(conf, acc, "-o", color=C["2.5d"], label="U-Net 2.5D")
ax[0].set_xlabel("probabilidad predicha"); ax[0].set_ylabel("fracción que realmente es articulación"); ax[0].legend(frameon=False)
ax[0].set_title("Diagrama de fiabilidad")
ax[1].bar(bins[:-1] + 0.05, n / n.sum(), 0.09, color=C["gris"]); ax[1].set_yscale("log")
ax[1].set_xlabel("probabilidad predicha"); ax[1].set_ylabel("fracción de vóxeles (escala log)"); ax[1].set_title("Distribución de probabilidades")
plt.tight_layout(); plt.show()
print(f"ECE (error de calibración esperado): {ece:.4f} sobre todos los vóxeles; {ece_fg:.3f} excluyendo el fondo evidente (p < 0,05)")
display(pd.DataFrame({"probabilidad predicha (media del tramo)": conf, "fracción real de articulación": acc,
                      "% de los vóxeles": 100 * n / n.sum()}).round(3).style.hide(axis="index"))
""")

md("""
**Lectura.** La curva queda **por debajo** de la diagonal: la red es **sobreconfiada**; cuando dice 0,9, la fracción
que realmente coincide con la referencia es menor. Parte de la diferencia se debe al ruido de la referencia (un
estándar de plata), pero la conclusión práctica es clara: la confianza que muestra la aplicación sirve como **señal
relativa** (comparar cortes o estudios), no como una probabilidad literal. Calibrarla es trabajo futuro.

### 7.4 Mapas de error
Verde: acierto. Rojo: la red marcó de más (falso positivo). Azul: la red no marcó lo que la referencia sí (falso
negativo). Se muestran los pacientes con peor, mediano y mejor Dice (o los que tengan imagen disponible), cada uno
con el modelo que no lo vio.
""")

code("""
def mapa_error(sl, pred, ref):
    rgb = np.stack([sl] * 3, -1).copy(); a = 0.55
    for m, col in ((pred & ref, (0.11, 0.69, 0.48)), (pred & ~ref, (0.93, 0.26, 0.21)), (~pred & ref, (0.16, 0.47, 0.84))):
        rgb[m] = (1 - a) * rgb[m] + a * np.array(col)
    return np.clip(rgb, 0, 1)

orden = sorted(VOLS, key=lambda c: recalc.loc[c, "dice"])            # del peor al mejor
if len(orden) > 3:
    orden = [orden[0], orden[len(orden) // 2], orden[-1]]            # peor, mediano y mejor
fig, ax = plt.subplots(len(orden), 4, figsize=(12, 3.0 * len(orden)), squeeze=False)
for r, c in enumerate(orden):
    ref, pred = REF[c] > 0, PRED[c]; con = np.nonzero(ref.any(axis=(1, 2)))[0]
    zs_ = [max(con.min() - 1, 0), con.min(), int(con[len(con) // 2]), min(con.max() + 1, ref.shape[0] - 1)]
    for a, z_, t in zip(ax[r], zs_, ("antes del primer corte", "primer corte", "corte central", "después del último")):
        a.imshow(mapa_error(VOLS[c][z_], pred[z_], ref[z_])[90:330, 40:360]); a.axis("off"); a.grid(False)
        a.set_title(f"{P(c)} · corte {z_ + 1} ({t})\\nDice del corte {dice(pred[z_], ref[z_]):.2f}", fontsize=8)
    ax[r, 0].text(-0.02, 0.5, f"{P(c)}\\nDice {recalc.loc[c, 'dice']:.3f}", transform=ax[r, 0].transAxes, ha="right", va="center", fontsize=9)
plt.tight_layout()
""")

md("""
**Lectura.** Se ven los tres patrones de error. (1) **Borde**: en el corte central la predicción cae sobre la
articulación y el error está en los márgenes de la banda (rojo y azul); en una estructura tan delgada, un par de
píxeles de diferencia ya reduce el Dice. (2) **Cortes de más**: en cortes anteriores o posteriores al rango de la
referencia la red puede seguir marcando la articulación (todo rojo), donde el criterio de anotación decidió que ya no
era identificable. (3) **Anatomía alterada**: en P3, el paciente con edema extenso y el de peor Dice, la red omite
parte de la articulación (azul).

### 7.5 Experimento exploratorio: aumento en la inferencia (TTA) con volteo horizontal
La anatomía es aproximadamente simétrica, así que se puede promediar la predicción de la imagen y la de su reflejo.
Se prueba en los pacientes con imagen disponible, cada uno con el modelo de la partición que **no lo vio** (los
mismos pesos que usa la aplicación, en media precisión). Es **exploratorio**: no se usó para elegir nada.
""")

code("""
from sij_infer import SIJSegmenter
seg = SIJSegmenter(ROOT / "app" / "model")
cfg = seg.cfg
filas = []
for c in VOLS:
    modelo = seg.models[FOLD_OF[c]]                                   # el modelo que no vio a este paciente
    t0 = time.time(); p0 = predict_volume(modelo, VOLS[c], cfg["mode"], cfg["size"]); t1 = time.time()
    p1 = predict_volume(modelo, VOLS[c], cfg["mode"], cfg["size"], tta_flip=True); t2 = time.time()
    filas.append({"paciente": P(c), "partición de prueba": FOLD_OF[c] + 1,
                  "dif. máx. con la predicción guardada": float(np.abs(p0 - PROB[c]).max()),
                  "Dice sin TTA": dice(postprocess(p0), REF[c] > 0), "Dice con TTA": dice(postprocess(p1), REF[c] > 0),
                  "segundos sin TTA": t1 - t0, "segundos con TTA": t2 - t1})
tta = pd.DataFrame(filas); tta["cambio"] = tta["Dice con TTA"] - tta["Dice sin TTA"]
display(tta.round(4).style.hide(axis="index"))
print(f"cambio medio de Dice con TTA: {tta.cambio.mean():+.4f} en {len(tta)} pacientes; mejora en "
      f"{int((tta.cambio > 0).sum())} de {len(tta)} (mayor cambio: {tta.loc[tta.cambio.abs().idxmax(), 'paciente']}, "
      f"{tta.cambio[tta.cambio.abs().idxmax()]:+.3f}); cuesta ~{tta['segundos con TTA'].mean() / tta['segundos sin TTA'].mean():.1f}x el tiempo")
if len(tta) >= 6:
    lo, hi = boot_ci(tta.cambio); w = stats.wilcoxon(tta["Dice con TTA"], tta["Dice sin TTA"])
    print(f"IC 95 % del cambio (bootstrap sobre pacientes): {lo:+.4f} a {hi:+.4f}; Wilcoxon pareado p = {w.pvalue:.3f} -> "
          + ("el intervalo incluye el cero: no hay evidencia de que el TTA mejore" if lo <= 0 <= hi else "el intervalo excluye el cero"))
else:
    print("con menos de 6 pacientes no se calcula el intervalo: descargue los datos (scripts/01 y 02) para usar los 9")
""")

md("""
**Lectura.** La columna «dif. máx. con la predicción guardada» confirma que los pesos desplegados reproducen las
predicciones de la validación cruzada (la pequeña diferencia se debe a guardarlos en media precisión). Con los nueve
pacientes, el TTA sube el Dice en la mayoría, pero poco y no en todos (en alguno lo baja): el intervalo de confianza
del cambio incluye el cero, así que **no hay evidencia de que mejore**, y duplica el tiempo de inferencia. Por eso no
se incorporó a la aplicación ni a los resultados reportados. Es un buen ejemplo de por qué conviene evaluar con todos
los pacientes: con solo tres, el efecto parecía el doble de grande.
""")

# ============================================================================================ 8. despliegue
md("""
## 8. Modelo desplegado: la misma inferencia que usa la aplicación
La aplicación usa el **ensamble de los 3 modelos** (promedio de probabilidades). Esta sección ejecuta exactamente su
código (`app/sij_infer.py`): leer el estudio, validar, segmentar, separar los lados y resumir.

**Nota.** Los casos de ejemplo pertenecen al conjunto de entrenamiento: dos de los tres modelos del ensamble vieron a
cada paciente, así que este resultado **no** es una estimación de desempeño (para eso está la sección 6).
""")

code("""
from sij_infer import load_volume, overlay, prob_overlay, summary_sheet, confidence_label
ej = ROOT / "app" / "examples" / "SIJ_6.nii.gz"
vol = load_volume(ej); res = seg.segment(vol); st = res["stats"]
zs_ = np.nonzero(np.array(st["area_izq"]) + np.array(st["area_der"]))[0]
print(f"{vol.name}: {st['cortes']} cortes | articulación en {st['cortes_con_asi']} (del {zs_.min() + 1} al {zs_.max() + 1}) | "
      f"confianza media {st['confianza_media']:.0%} ({confidence_label(st['confianza_media'])[1]}) | {st['segundos']:.1f} s")
zb = int(np.argmax(np.array(st["area_izq"]) + np.array(st["area_der"])))
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
ax[0].imshow(overlay(res["vol01"][zb], res["labels"][zb])); ax[0].set_title(f"Articulación delimitada (corte {zb + 1})")
ax[1].imshow(prob_overlay(res["vol01"][zb], res["prob"][zb])); ax[1].set_title("Mapa de confianza")
for a in ax[:2]: a.axis("off"); a.grid(False)
x = np.arange(1, st["cortes"] + 1)
ax[2].plot(x, st["area_izq"], color="#5ac3f0", label="izquierda (imagen)"); ax[2].plot(x, st["area_der"], color="#e16e5f", label="derecha (imagen)")
ax2 = ax[2].twinx(); ax2.plot(x, [np.nan if v is None else 100 * v for v in st["confianza_corte"]], "k:", label="confianza (%)")
ax2.set_ylim(50, 100); ax2.grid(False); ax2.set_ylabel("confianza del corte (%)")
ax[2].set_xlabel("corte"); ax[2].set_ylabel("área (px)"); ax[2].legend(frameon=False, loc="upper left"); ax[2].set_title("Tamaño y confianza por corte")
plt.tight_layout()
""")

code("""
# El resumen en imagen que la aplicación permite descargar
hoja = summary_sheet(res["vol01"], res["labels"], vol.name, st)
plt.figure(figsize=(11, 10)); plt.imshow(hoja); plt.axis("off"); plt.grid(False); plt.tight_layout()
""")

code("""
# Robustez: los archivos que no sirven producen un mensaje claro para el usuario, no un error técnico
import tempfile
tmp = Path(tempfile.mkdtemp())
(tmp / "informe.pdf").write_bytes(b"%PDF-1.4"); (tmp / "IM0001.dcm").write_bytes(b"0" * 200)
(tmp / "roto.nii.gz").write_bytes(b"esto no es un nifti"); (tmp / "SIJ_1_400_400_18_2_.raw").write_bytes(b"0" * 1000)
for f in sorted(tmp.iterdir()):
    try:
        load_volume(f)
    except ValueError as err:
        print(f"{f.name:28s} -> {err}")
""")

md("""
La aplicación (`app/app.py`, Gradio) añade la interfaz para el usuario final: casos de ejemplo a un clic, una
«lectura rápida» en una frase, semáforo de confianza, visor por corte con tres vistas y descarga del resumen. Se
ejecuta localmente o con Docker:

```bash
python app/app.py        # http://127.0.0.1:7860
```
""")

# ============================================================================================ 9. conclusiones
md("""
## 9. Conclusiones, limitaciones y reproducibilidad
**Hallazgos**
- **MedSAM, guiado con cajas, es un buen asistente de anotación** para la ASI: con 72 cajas se obtuvo la referencia de
  los 9 volúmenes y solo hubo que corregir a mano una cuarta parte de los cortes. Con un clic, en cambio, no sirve.
- **Una U-Net 2.5D compacta segmenta sin indicaciones** con un Dice de 0,64 en validación cruzada por paciente. No
  mejora a la 2D de forma significativa, pero es más estable; el preentrenamiento en ImageNet sí es determinante.
- **El modelo localiza la articulación, pero falla en sus extremos** (sección 7.1 y 7.4) y es **sobreconfiado**
  (sección 7.3).

**Limitaciones**
- La referencia es un estándar de plata: se corrigió con apoyo de un asistente de IA y **sin radiólogo**.
- Nueve pacientes de un solo protocolo, todos con sacroileítis y sin metadatos: no hay validación externa.
- La parada temprana se decidió con un solo paciente de validación por partición.
- El modelo delimita la anatomía: **no diagnostica** la sacroileítis. No es un dispositivo médico.

**Trabajo futuro**: revisión de las máscaras por un radiólogo de la FSFB; validación externa con su cohorte (lectura de
DICOM); un criterio explícito de inicio y fin de la articulación; calibrar la confianza; más pacientes y comparación
con nnU-Net.

**Reproducibilidad.** Cada etapa tiene su script (`scripts/01` a `07`), las semillas y las versiones de las bibliotecas
están fijadas, los datos se verifican con SHA-256 y la aplicación tiene pruebas automáticas (`python -m pytest tests`).
Este notebook se regenera y ejecuta con `python notebooks/make_notebook.py`.
""")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-run", action="store_true")
    args = ap.parse_args()
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb["metadata"]["language_info"] = {"name": "python"}
    nbf.write(nb, OUT)
    print("notebook:", OUT)
    if not args.no_run:
        from nbclient import NotebookClient

        client = NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(HERE)}})
        try:
            client.execute()
        finally:
            nbf.write(nb, OUT)  # se guarda también si falla, para ver en qué celda
        print("ejecutado sin errores")


if __name__ == "__main__":
    main()
