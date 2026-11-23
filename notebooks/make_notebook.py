"""Construye (y opcionalmente ejecuta) el notebook del proyecto: notebooks/Proyecto_SIJ.ipynb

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


md("""
# Segmentación de la articulación sacroilíaca en RM con anotación asistida (MedSAM) y U-Net 2.5D
**MINE-4210 Análisis con Deep Learning — Universidad de los Andes — Grupo 09**
Cristian Ochoa · David Abril · Andrés Lamprea · Yefran Céspedes

Este notebook recorre el proceso de aprendizaje completo: **datos → anotación asistida → modelo →
entrenamiento y validación por paciente → resultados → despliegue**. Para que se ejecute de principio a fin
en pocos minutos, por defecto **carga los resultados ya calculados** por los scripts de `scripts/`.
Las celdas marcadas con `RUN_*` permiten repetir los pasos costosos (en CPU, la validación cruzada toma
del orden de una hora por variante; en GPU, minutos).
""")

code("""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Image, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from sij.io import read_raw_volume
from sij.prompts import load_prompts, boxes_for_case, n_interactions
from sij.viz import montage
from sij.metrics import all_metrics

RUN_SAM = False        # True: vuelve a correr MedSAM sobre un corte de ejemplo (~15 s en CPU)
RUN_TRAINING = False   # True: repite la validación cruzada (lento en CPU)
TAB, FIG = ROOT / "results" / "tables", ROOT / "results" / "figures"
print("raíz del proyecto:", ROOT)
""")

md("""
## 1. Datos
Conjunto público *Knee and sacroiliac joints MRI scans* (Gut, 2022; Mendeley Data; CC BY 4.0). Se usan los
**9 volúmenes de articulación sacroilíaca**: archivos `.raw` de 16 bits *big-endian*, 400 × 400 píxeles y
18–24 cortes; la geometría está codificada en el nombre (`SIJ_paciente_ancho_alto_cortes_2_.raw`).
No hay máscaras, espaciado de vóxel ni orientación anatómica. `scripts/01_download_data.py` descarga y
verifica cada archivo con SHA-256; `scripts/02_prepare_volumes.py` normaliza (percentiles 0,5–99,5) y
calcula estadísticas.
""")

code("""
eda = pd.read_csv(TAB / "eda_volumes.csv")
print("cortes totales:", eda.cortes.sum())
eda[["caso", "cortes", "alto", "ancho", "min", "max", "p50", "p99", "frac_ceros"]]
""")

code("""
vol, info = read_raw_volume(next((ROOT / "data" / "raw").glob("SIJ_6_*_.raw")))
print(info, vol.dtype, vol.shape)
v01 = np.load(ROOT / "data" / "volumes" / "SIJ_6.npz")["norm"].astype("float32")
montage(v01, slices=range(4, 16, 2), ncols=6, crop=(40, 100, 360, 330), panel_in=2.2, title="SIJ_6 (STIR coronal oblicua)");
""")

md("""
**Observaciones.** Secuencia STIR (grasa suprimida, líquido brillante), cortes de anterior a posterior. La
intensidad máxima varía mucho entre volúmenes (de ~550 a ~2900), por eso se normaliza cada volumen por sus
propios percentiles. Varios pacientes muestran **edema óseo** (zonas brillantes junto a la articulación).
""")

md("""
## 2. Anotación asistida (SAM / MedSAM + corrección registrada)
**Criterio:** región periarticular de cada ASI = línea articular + hueso subcondral del sacro y del ilion, en
los cortes donde la interfaz sacro-ilíaca es identificable; izquierda y derecha por separado.

1. **Prompts**: cajas en 4 cortes clave por articulación (8 por volumen) e interpolación lineal en los cortes
   intermedios (`data/prompts/prompts.json`).
2. **Máscaras iniciales**: SAM ViT-B y MedSAM ViT-B sin reentrenar (`scripts/03_generate_initial_masks.py`).
3. **Corrección**: postprocesado automático + operaciones manuales registradas en
   `data/prompts/corrections.json` (`scripts/04_build_reference_masks.py`).
""")

code("""
prompts = load_prompts(ROOT / "data" / "prompts" / "prompts.json")
spec = prompts["SIJ_6"]
print("cajas dibujadas en SIJ_6:", n_interactions(spec), "| cortes con caja:", len(boxes_for_case(spec)))
boxes = {z: list(b.values()) for z, b in boxes_for_case(spec).items()}
masks = {k: np.load(ROOT / "data" / f"masks_{k}" / "SIJ_6.npy") > 0 for k in ("medsam", "ref")}
montage(v01, slices=[6, 9, 12, 14], masks=masks, boxes=boxes, crop=(50, 120, 350, 320), ncols=4, panel_in=3);
""")

code("""
if RUN_SAM:
    from sij.samseg import PromptSegmenter
    seg = PromptSegmenter("medsam")
    se = seg.embed(v01[9])
    prob = seg.predict(se, [boxes_for_case(spec)[9]["L"], boxes_for_case(spec)[9]["R"]])
    print("píxeles segmentados por articulación:", (prob > 0.5).sum(axis=(1, 2)))
else:
    print("RUN_SAM=False: se usan las máscaras guardadas en data/masks_medsam/")
""")

code("""
corr = json.loads((ROOT / "data" / "prompts" / "corrections.json").read_text(encoding="utf-8"))
for case in [c for c in corr if c.startswith("SIJ_")]:
    print(f"{case}: {len(corr[case]['ops'])} operaciones — {corr[case]['notes'][:110]}...")
""")

code("""
effort = pd.read_csv(TAB / "annotation_effort.csv")
display(effort)
agree = pd.read_csv(TAB / "annotation_agreement.csv")
agree.groupby(["modelo", "etapa"])[["dice", "iou", "sensibilidad", "precision", "hd95_px"]].agg(["mean", "std"]).round(3)
""")

code("""
display(Image(filename=str(FIG / "fig_annotation_examples.png"), width=700))
""")

md("""
**Cajas frente a un clic.** La propuesta (Etapa 1) planteaba comparar puntos y cajas como indicación. En los
mismos cortes se segmentó con un solo clic, en el centro de la caja o en el punto «ideal» de la referencia (el
más alejado de su borde), evaluando los dos modos de salida del decodificador (`scripts/04b_prompt_comparison.py`).
""")

code("""
pc = pd.read_csv(TAB / "prompt_comparison.csv")
per_case = pc.groupby(["modelo", "prompt", "caso"])["dice"].mean().reset_index()
per_case.groupby(["modelo", "prompt"])["dice"].agg(["mean", "std"]).round(3).unstack(0)
""")

md("""
**Lectura.** MedSAM produce bandas coherentes a lo largo de la articulación en la mayoría de los cortes; SAM,
con las mismas cajas, da máscaras más delgadas y fragmentadas. Las fallas de MedSAM siguen tres patrones:
rellena la caja cuando hay edema extenso, invade vasos que cruzan la articulación y no distingue la
interfaz en los cortes más posteriores. Nota: la referencia se construyó desde MedSAM, lo que favorece a
MedSAM en la comparación, y fue revisada con apoyo de un asistente de IA, sin radiólogo (*estándar de plata*).
""")

md("""
## 3. Modelo: U-Net 2D vs 2.5D
- U-Net con codificador **ResNet18 preentrenado en ImageNet** (`segmentation_models_pytorch`), decodificador
  ligero (128-64-32-16-16), salida sigmoide.
- **2.5D**: cortes z−1, z, z+1 como 3 canales; **2D**: el corte z replicado en 3 canales (solo cambia el contexto).
- Entrada reducida a 256 × 256 (solo CPU); la evaluación se hace a 400 × 400.
- Pérdida BCE + Dice suave; AdamW (5e-4); *ReduceLROnPlateau*; parada temprana (paciencia 8) sobre el Dice de
  validación; aumento de datos (volteo, afín, brillo/contraste/gamma, ruido).
""")

code("""
import torch
from sij.data import SliceDataset, train_transform
from sij.model import build_unet
ds = SliceDataset(["SIJ_6"], ROOT / "data" / "masks_ref", "2.5d", 256, transform=train_transform())
x, y = ds[10]
print("entrada:", tuple(x.shape), "| máscara:", tuple(y.shape))
m = build_unet("resnet18", pretrained=False)
print(f"parámetros: {sum(p.numel() for p in m.parameters()) / 1e6:.1f} M")
fig, ax = plt.subplots(1, 4, figsize=(11, 3))
for i, t in enumerate(["z-1", "z", "z+1"]):
    ax[i].imshow(x[i], cmap="gray"); ax[i].set_title(t); ax[i].axis("off")
ax[3].imshow(y[0], cmap="gray"); ax[3].set_title("máscara (aumentada)"); ax[3].axis("off");
""")

md("""
## 4. Entrenamiento y validación cruzada por paciente
3 particiones: en cada una, 3 pacientes de prueba; de los 6 restantes, 1 de validación (parada temprana) y 5
de entrenamiento. Las particiones son las mismas para 2D y 2.5D (comparación pareada) y ningún paciente
aparece a la vez en entrenamiento y prueba.
""")

code("""
if RUN_TRAINING:
    import subprocess
    for mode in ("2.5d", "2d"):
        subprocess.run([sys.executable, str(ROOT / "scripts" / "05_train_cv.py"), "--mode", mode,
                        "--epochs", "30", "--patience", "8"], check=True)
print(json.loads((ROOT / "results" / "cv" / "25d" / "folds.json").read_text()))
display(Image(filename=str(FIG / "fig_learning_curves.png"), width=750))
""")

md("""
Las curvas muestran que la pérdida de entrenamiento baja de forma sostenida mientras el Dice de validación
(un solo paciente) fluctúa, con caídas transitorias: por eso se usa parada temprana con paciencia y se
guarda el mejor modelo de cada partición. La brecha entre entrenamiento y validación indica el riesgo de
sobreajuste propio de entrenar con 5 pacientes.
""")

md("""
Resultados por experimento (`tag`): `2d`, `25d` y `25d_scratch` (ablación: U-Net 2.5D sin preentrenamiento en
ImageNet, mismas particiones y presupuesto de épocas). Se reportan media ± DE entre pacientes, IC 95 % por
*bootstrap* sobre pacientes y la prueba de Wilcoxon pareada (exploratoria, n = 9).
""")

code("""
cv = pd.concat([pd.read_csv(f) for f in sorted(TAB.glob("cv_*_per_case.csv"))])
metrics = ["dice", "iou", "sensibilidad", "precision", "hd95_px", "dice_L", "dice_R", "corte_acc"]
display(cv.groupby(["tag", "variante"])[metrics].agg(["mean", "std"]).round(3))
display(cv[cv.variante == "post"].pivot_table(index="caso", columns="tag", values="dice").round(3))
display(pd.read_csv(TAB / "summary_ci.csv"))
pd.read_csv(TAB / "summary_2d_vs_25d.csv")
""")

code("""
display(Image(filename=str(FIG / "fig_cv_dice.png"), width=650))
display(Image(filename=str(FIG / "fig_unet_examples.png"), width=750))
""")

md("""
## 5. Modelo desplegado (ensamble) sobre un volumen
La app usa el **ensamble de los 3 modelos de la validación cruzada** (promedio de probabilidades), cada uno
seleccionado por parada temprana. Aquí se ejecuta el mismo código de inferencia de la app.
""")

code("""
sys.path.insert(0, str(ROOT / "app"))
from sij_infer import SIJSegmenter, load_volume, overlay
seg = SIJSegmenter(ROOT / "app" / "model")
res = seg.segment(load_volume(ROOT / "app" / "examples" / "SIJ_6.nii.gz"))
st = res["stats"]
print({k: st[k] for k in ("cortes", "cortes_con_asi", "voxeles_total", "voxeles_izq", "voxeles_der")})
z = int(np.argmax(np.array(st["area_izq"]) + np.array(st["area_der"])))
plt.figure(figsize=(5, 5)); plt.imshow(overlay(res["vol01"][z], res["labels"][z])); plt.axis("off")
plt.title(f"SIJ_6, corte {z} (caso visto en entrenamiento por 2 de los 3 modelos)");
""")

md("""
## 6. Despliegue
`app/` contiene una aplicación **Gradio** autocontenida: carga de `.raw` / NIfTI / imagen, visor por corte
con la segmentación superpuesta, área por corte, resumen y descarga de la máscara en NIfTI. Se publica en
Hugging Face Spaces (CPU gratuita) y también puede ejecutarse con Docker (`app/Dockerfile`).

```bash
cd app && pip install -r requirements.txt && python app.py
```

## 7. Conclusiones
- MedSAM es un asistente de anotación útil para la ASI: pocas cajas bastan y sus fallas son identificables.
- Una U-Net 2.5D compacta aprende la tarea con 9 pacientes y no requiere indicaciones del usuario.
- Limitaciones: referencia sin validación radiológica, 9 pacientes de un solo protocolo, sin espaciado de vóxel.
- Trabajo futuro: revisión por un radiólogo de la FSFB, validación externa con su cohorte, ajuste de MedSAM con
  las máscaras corregidas y comparación con nnU-Net.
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
        client.execute()
        nbf.write(nb, OUT)
        print("ejecutado sin errores")


if __name__ == "__main__":
    main()
