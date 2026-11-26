"""Figuras y tablas resumen para el artículo y la presentación.

Genera (si existen las entradas correspondientes):
    results/figures/fig_dataset.png             un corte representativo por paciente
    results/figures/fig_pipeline.png            diagrama del pipeline
    results/figures/fig_annotation_examples.png SAM vs MedSAM vs referencia
    results/figures/fig_annotation_agreement.png Dice de las máscaras iniciales vs referencia
    results/figures/fig_learning_curves.png     curvas de entrenamiento/validación por fold
    results/figures/fig_cv_dice.png             Dice por paciente, 2D vs 2.5D (pareado)
    results/figures/fig_unet_examples.png       predicciones de la U-Net (mejor/mediano/peor)
    results/tables/summary_*.csv                tablas resumen
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sij.prompts import boxes_for_case, load_prompts  # noqa: E402

FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"
DATA = ROOT / "data"
CASES = [f"SIJ_{i}" for i in range(1, 10)]

# Colores por entidad (paleta de referencia validada; ver README)
COL = {"ref": "#1baf7a", "medsam": "#2a78d6", "sam": "#eb6834", "2.5d": "#6250d6", "2d": "#eda100"}
NAME = {"ref": "Referencia", "medsam": "MedSAM", "sam": "SAM", "2.5d": "U-Net 2.5D", "2d": "U-Net 2D"}
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold",
    "legend.frameon": False, "savefig.dpi": 200, "figure.facecolor": "white",
    "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
})


def es(v: float, nd: int = 3) -> str:
    """Número con coma decimal (el artículo está en español)."""
    return f"{v:.{nd}f}".replace(".", ",")


def comma_axis(ax, nd: int = 1) -> None:
    from matplotlib.ticker import FuncFormatter

    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: es(v, nd)))


def vol(case: str) -> np.ndarray:
    f = DATA / "volumes" / f"{case}.npz"
    if f.exists():
        return np.load(f)["norm"].astype(np.float32)
    # sin data/volumes (datos no descargados): los ejemplos de la app traen el mismo volumen original en NIfTI
    from sij.io import load_nifti, normalize_volume

    return normalize_volume(load_nifti(ROOT / "app" / "examples" / f"{case}.nii.gz")[0])


def mid_slice(case: str) -> int:
    spec = load_prompts(DATA / "prompts" / "prompts.json")[case]["L"]
    return (spec["z_range"][0] + spec["z_range"][1]) // 2


def contour(ax, m, color, lw=1.3):
    if m.any():
        ax.contour(m.astype(float), levels=[0.5], colors=[color], linewidths=lw)


def fig_dataset() -> None:
    fig, axes = plt.subplots(3, 3, figsize=(7.0, 5.6))
    for ax, case in zip(axes.ravel(), CASES):
        v = vol(case)
        z = mid_slice(case)
        ax.imshow(v[z, 60:340, 30:370], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{case} (corte {z} de {v.shape[0]})", fontsize=8, fontweight="normal")
        ax.axis("off")
    fig.tight_layout(pad=0.5)
    fig.savefig(FIG / "fig_dataset.png")
    plt.close(fig)


def fig_pipeline() -> None:
    steps = [
        ("Datos", "9 volúmenes RM STIR\n.raw 16 bits big-endian\n400×400×18–24"),
        ("Preprocesamiento", "Lectura y normalización\n(percentiles 0,5–99,5)\nNIfTI + revisión visual"),
        ("Prompts", "Cajas en 4 cortes clave\npor articulación\n+ interpolación"),
        ("SAM / MedSAM", "Máscaras iniciales\n(ViT-B, sin\nreentrenamiento)"),
        ("Corrección", "Postproceso automático\n+ correcciones\nregistradas (JSON)"),
        ("U-Net 2D / 2.5D", "ResNet18 ImageNet\nBCE + Dice\naumento de datos"),
        ("Evaluación", "VC por paciente (3 folds)\nDice, IoU, HD95\nsensibilidad, precisión"),
        ("Despliegue", "Ensamble de los 3\nmodelos (VC)\nApp Gradio local / Docker"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 2)
    ax.axis("off")
    pos = [(0.5 + i, 1.5) for i in range(4)] + [(3.5 - i, 0.5) for i in range(4)]
    fills = ["#f0efec"] * 2 + ["#e2edfb"] * 3 + ["#ece9fb"] * 2 + ["#e6f6ef"]
    for (title, body), (x, y), fc in zip(steps, pos, fills):
        ax.add_patch(FancyBboxPatch((x - 0.44, y - 0.38), 0.88, 0.76, boxstyle="round,pad=0.01,rounding_size=0.06",
                                    fc=fc, ec=AXIS, lw=0.8))
        ax.text(x, y + 0.24, title, ha="center", va="center", fontsize=8, fontweight="bold", color=INK)
        ax.text(x, y - 0.08, body, ha="center", va="center", fontsize=6.3, color=INK2, linespacing=1.25)
    for i in range(len(pos) - 1):
        (x0, y0), (x1, y1) = pos[i], pos[i + 1]
        if y0 == y1:
            a = FancyArrowPatch((x0 + 0.45 * np.sign(x1 - x0), y0), (x1 - 0.45 * np.sign(x1 - x0), y1),
                                arrowstyle="-|>", mutation_scale=8, color=MUTED, lw=0.9)
        else:
            a = FancyArrowPatch((x0, y0 - 0.39), (x1, y1 + 0.39), arrowstyle="-|>", mutation_scale=8,
                                color=MUTED, lw=0.9)
        ax.add_patch(a)
    ax.text(0.06, 1.97, "Anotación asistida", fontsize=7, color=COL["medsam"], va="top")
    ax.text(0.06, 0.06, "Aprendizaje y despliegue", fontsize=7, color=COL["2.5d"], va="bottom")
    fig.tight_layout(pad=0.2)
    fig.savefig(FIG / "fig_pipeline.png")
    plt.close(fig)


def _box(ax, x, y, w, h, title, body="", fc="#f0efec", fs=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.04", fc=fc, ec=AXIS, lw=0.8))
    ax.text(x + w / 2, y + h - 0.09 if body else y + h / 2, title, ha="center", va="top" if body else "center",
            fontsize=fs, fontweight="bold", color=INK)
    if body:
        ax.text(x + w / 2, y + h / 2 - 0.06, body, ha="center", va="center", fontsize=6.2, color=INK2, linespacing=1.3)


def _arrow(ax, p0, p1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=8, color=MUTED, lw=0.9))


def fig_model_deploy() -> None:
    """(a) Esquema U-Net 2.5D; (b) arquitectura de despliegue."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.3), gridspec_kw={"width_ratios": [1.05, 1]})
    for ax in (a, b):
        ax.set_xlim(0, 3.2)
        ax.set_ylim(0, 1.6)
        ax.axis("off")
    # (a) U-Net 2.5D
    v = vol("SIJ_6")
    for k, dz in enumerate((-1, 0, 1)):
        ins = a.inset_axes([0.02 + 0.035 * k, 0.30 - 0.06 * k, 0.24, 0.55], transform=a.transAxes)
        ins.imshow(v[10 + dz, 110:320, 50:350], cmap="gray", vmin=0, vmax=1)
        ins.set_xticks([]); ins.set_yticks([])
        for s in ins.spines.values():
            s.set_edgecolor(AXIS)
    a.text(0.5, 0.12, "cortes z-1, z, z+1\n(3 canales, 256×256)", ha="center", fontsize=6.2, color=INK2)
    _box(a, 1.20, 0.92, 0.80, 0.52, "Codificador", "ResNet18\n(ImageNet)", fc="#ece9fb")
    _box(a, 1.20, 0.18, 0.80, 0.52, "Decodificador", "U-Net\n(skip connections)", fc="#ece9fb")
    _box(a, 2.25, 0.46, 0.92, 0.66, "Máscara (corte z)", "sigmoide > 0,5\n+ 2 componentes\n3D mayores", fc="#e6f6ef",
         fs=7.0)
    _arrow(a, (1.0, 0.85), (1.2, 1.12))
    _arrow(a, (1.6, 0.92), (1.6, 0.70))
    _arrow(a, (2.0, 0.44), (2.3, 0.70))
    a.set_title("(a) U-Net 2.5D", fontsize=8.5, loc="left")
    # (b) despliegue
    _box(b, 0.05, 0.55, 0.62, 0.55, "Usuario", "navegador web", fc="#f0efec")
    b.add_patch(FancyBboxPatch((0.88, 0.08), 2.27, 1.40, boxstyle="round,pad=0.01,rounding_size=0.05",
                               fc="white", ec=COL["medsam"], lw=0.9, ls="--"))
    b.text(2.0, 1.40, "Computador local (CPU) / contenedor Docker", ha="center", va="top", fontsize=6.4,
           color=COL["medsam"])
    _box(b, 1.00, 0.62, 0.95, 0.58, "Interfaz Gradio", "carga .raw/.nii/.png\nhallazgos y visor\ndescarga NIfTI",
         fc="#e2edfb")
    _box(b, 2.10, 0.62, 0.95, 0.58, "sij_infer.py", "normalización\nensamble U-Net 2.5D\nestadísticas", fc="#ece9fb")
    _box(b, 2.10, 0.14, 0.95, 0.38, "Pesos del modelo", "fold0–2.pt (fp16)", fc="#e6f6ef", fs=6.8)
    _arrow(b, (0.67, 0.86), (1.0, 0.91))
    _arrow(b, (1.95, 0.91), (2.1, 0.91))
    _arrow(b, (2.57, 0.52), (2.57, 0.62))
    b.set_title("(b) Arquitectura de despliegue", fontsize=8.5, loc="left")
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "fig_model_deploy.png")
    plt.close(fig)


def fig_slide_hero(case: str = "SIJ_6", z: int = 10) -> None:
    """Imagen de portada: corte de RM con la referencia superpuesta, fondo índigo."""
    f = DATA / "masks_ref" / f"{case}.npy"
    if not f.exists():
        return
    from scipy import ndimage as ndi

    v = vol(case)[z, 95:335, 45:355]
    lab = np.load(f)[z, 95:335, 45:355]
    rgb = np.stack([v] * 3, axis=-1)
    for val, col in ((1, (0x1b, 0xaf, 0x7a)), (2, (0x62, 0x50, 0xd6))):
        m = lab == val
        c = np.array(col) / 255.0
        rgb[m] = 0.55 * rgb[m] + 0.45 * c
        edge = m & ~ndi.binary_erosion(m, iterations=2)
        rgb[edge] = c
    fig = plt.figure(figsize=(4.6, 3.6), facecolor="#1f1b4d")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(np.clip(rgb, 0, 1))
    ax.axis("off")
    fig.savefig(FIG / "slide_hero.png", facecolor="#1f1b4d", dpi=220)
    plt.close(fig)


def fig_annotation_examples(examples=(("SIJ_3", 8), ("SIJ_6", 10))) -> None:
    needed = [DATA / f"masks_{k}" / f"{c}.npy" for c, _ in examples for k in ("sam", "medsam", "ref")]
    if not all(f.exists() for f in needed):
        print("  (fig_annotation_examples omitida: faltan máscaras)")
        return
    fig, axes = plt.subplots(len(examples), 3, figsize=(6.6, 1.62 * len(examples) + 0.35))
    for r, (case, z) in enumerate(examples):
        v = vol(case)
        prompts = boxes_for_case(load_prompts(DATA / "prompts" / "prompts.json")[case])
        for c, key in enumerate(["sam", "medsam", "ref"]):
            ax = axes[r, c]
            m = np.load(DATA / f"masks_{key}" / f"{case}.npy")[z] > 0
            ax.imshow(v[z, 100:320, 40:360], cmap="gray", vmin=0, vmax=1, extent=(40, 360, 320, 100))
            ax.contour(np.arange(40, 360), np.arange(100, 320), m[100:320, 40:360].astype(float), levels=[0.5],
                       colors=[COL[key]], linewidths=1.3)
            if key != "ref":
                for b in prompts.get(z, {}).values():
                    ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False,
                                               ec="#facc15", lw=0.8, ls="--"))
            ax.set_xticks([]); ax.set_yticks([])
            ax.grid(False)
            if r == 0:
                ax.set_title(NAME[key] + (" (caja = prompt)" if key != "ref" else " (corregida)"),
                             color=INK, fontsize=9)
            if c == 0:
                ax.set_ylabel(f"{case.replace('SIJ_', 'P')}, corte {z}", fontsize=8)
    fig.tight_layout(pad=0.4)
    fig.savefig(FIG / "fig_annotation_examples.png")
    plt.close(fig)


def fig_annotation_agreement() -> None:
    f = TAB / "annotation_agreement.csv"
    if not f.exists():
        return
    ag = pd.read_csv(f)
    ag = ag[ag.etapa == "inicial"]
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    x = np.arange(len(CASES))
    for k, (model, dx) in enumerate((("sam", -0.12), ("medsam", 0.12))):
        d = ag[ag.modelo == model].set_index("caso").reindex(CASES)["dice"].values
        ax.scatter(x + dx, d, s=36, color=COL[model], edgecolor="white", linewidth=0.8, zorder=3,
                   label=f"{NAME[model]} (media {es(np.nanmean(d))})")
        ax.hlines(np.nanmean(d), -0.5, len(CASES) - 0.5, color=COL[model], lw=1.0, ls="--", zorder=2)
    ax.set_xticks(x, [c.replace("SIJ_", "P") for c in CASES])
    ax.set_xlim(-0.5, len(CASES) - 0.5)
    ax.set_ylim(0, 1.02)
    comma_axis(ax)
    ax.set_ylabel("Dice vs. referencia")
    ax.set_xlabel("Paciente")
    ax.legend(loc="lower left", ncol=2, fontsize=8)
    fig.tight_layout(pad=0.4)
    fig.savefig(FIG / "fig_annotation_agreement.png")
    plt.close(fig)


def fig_learning_curves(tags=("2d", "25d")) -> None:
    available = [t for t in tags if (ROOT / "results" / "cv" / t).exists()]
    if not available:
        return
    fig, axes = plt.subplots(len(available), 2, figsize=(6.8, 2.3 * len(available)), squeeze=False)
    styles = ["-", "--", ":"]
    for r, tag in enumerate(available):
        mode = "2.5d" if tag == "25d" else "2d"
        for k in range(3):
            f = ROOT / "results" / "cv" / tag / f"fold{k}" / "history.csv"
            if not f.exists():
                continue
            h = pd.read_csv(f)
            axes[r, 0].plot(h.epoch, h.train_loss, color=COL[mode], ls=styles[k], lw=1.4, label=f"fold {k + 1}")
            axes[r, 1].plot(h.epoch, h.val_dice, color=COL[mode], ls=styles[k], lw=1.4, label=f"fold {k + 1}")
            best = h.val_dice.idxmax()
            axes[r, 1].scatter(h.epoch[best], h.val_dice[best], s=30, color=COL[mode], edgecolor=INK, lw=0.6, zorder=3)
        axes[r, 0].set_title(f"{NAME[mode]}: pérdida de entrenamiento (BCE + Dice)", fontsize=8.5)
        axes[r, 1].set_title(f"{NAME[mode]}: Dice en validación (punto = mejor época)", fontsize=8.5)
        axes[r, 1].set_ylim(0, 1)
        for ax in axes[r]:
            ax.set_xlabel("Época")
            comma_axis(ax)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=7)
    fig.tight_layout(pad=0.4)
    fig.savefig(FIG / "fig_learning_curves.png")
    plt.close(fig)


def fig_slide_curves(tag: str = "25d", mode: str = "2.5d") -> None:
    """Curvas de la U-Net 2.5D en formato vertical y letra más grande (para la presentación)."""
    d = ROOT / "results" / "cv" / tag
    if not d.exists():
        return
    fig, axes = plt.subplots(2, 1, figsize=(4.4, 4.6))
    styles = ["-", "--", ":"]
    for k in range(3):
        f = d / f"fold{k}" / "history.csv"
        if not f.exists():
            continue
        h = pd.read_csv(f)
        axes[0].plot(h.epoch, h.train_loss, color=COL[mode], ls=styles[k], lw=1.6, label=f"fold {k + 1}")
        axes[1].plot(h.epoch, h.val_dice, color=COL[mode], ls=styles[k], lw=1.6, label=f"fold {k + 1}")
        best = h.val_dice.idxmax()
        axes[1].scatter(h.epoch[best], h.val_dice[best], s=36, color=COL[mode], edgecolor=INK, lw=0.7, zorder=3)
    axes[0].set_title("Pérdida de entrenamiento (BCE + Dice)", fontsize=10)
    axes[1].set_title("Dice en validación (punto = época elegida)", fontsize=10)
    axes[1].set_ylim(0, 1)
    for ax in axes:
        ax.set_xlabel("Época", fontsize=9)
        ax.tick_params(labelsize=8.5)
        comma_axis(ax)
        ax.legend(fontsize=8)
    fig.tight_layout(pad=0.4)
    fig.savefig(FIG / "slide_curves_25d.png")
    plt.close(fig)


def load_cv(tags=("2d", "25d")) -> pd.DataFrame | None:
    """Resultados por paciente de la validación cruzada de los experimentos indicados (por etiqueta)."""
    frames = [pd.read_csv(TAB / f"cv_{t}_per_case.csv") for t in tags if (TAB / f"cv_{t}_per_case.csv").exists()]
    return pd.concat(frames, ignore_index=True) if frames else None


def bootstrap_ci(x, n: int = 10000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """IC del 95 % por bootstrap percentil de la media (remuestreo de pacientes)."""
    x = np.asarray(x, dtype=float)
    means = np.random.default_rng(seed).choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def dice_post(tag: str) -> pd.Series | None:
    f = TAB / f"cv_{tag}_per_case.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    return d[d.variante == "post"].set_index("caso")["dice"].reindex(CASES)


def extra_stats() -> None:
    """IC bootstrap, ablación sin preentrenamiento y sensibilidad al umbral (solo análisis, no selección)."""
    from scipy.stats import wilcoxon
    from sij.metrics import dice
    from sij.train import postprocess

    rows = []
    series = {t: dice_post(t) for t in ("2d", "25d", "25d_scratch")}
    for t, s in series.items():
        if s is not None and s.notna().all():
            lo, hi = bootstrap_ci(s.values)
            rows.append({"nombre": t, "media": s.mean(), "ci_low": lo, "ci_high": hi})
    for a, b in (("25d", "2d"), ("25d", "25d_scratch")):
        if series[a] is not None and series[b] is not None and series[b].notna().all():
            diff = (series[a] - series[b]).values
            lo, hi = bootstrap_ci(diff)
            rows.append({"nombre": f"dif_{a}_{b}", "media": diff.mean(), "ci_low": lo, "ci_high": hi})
    if rows:
        pd.DataFrame(rows).round(4).to_csv(TAB / "summary_ci.csv", index=False)
    if series["25d_scratch"] is not None and series["25d_scratch"].notna().all():
        a, b = series["25d"], series["25d_scratch"]
        st = wilcoxon(a, b)
        pd.DataFrame([{"dice_pre": a.mean(), "dice_scratch": b.mean(), "dif_media": (a - b).mean(),
                       "pacientes_pre_mejor": int((a > b).sum()), "wilcoxon_W": st.statistic,
                       "p_valor": st.pvalue}]).round(4).to_csv(TAB / "summary_ablation.csv", index=False)
    if all((ROOT / "results" / "cv" / "25d" / f"pred_{c}.npz").exists() for c in CASES):
        refs = {c: np.load(DATA / "masks_ref" / f"{c}.npy") > 0 for c in CASES}
        probs = {c: np.load(ROOT / "results" / "cv" / "25d" / f"pred_{c}.npz")["prob"].astype(np.float32)
                 for c in CASES}
        thr_rows = []
        for thr in (0.3, 0.4, 0.5, 0.6, 0.7):
            ds = [dice(postprocess(probs[c], thr=thr), refs[c]) for c in CASES]
            thr_rows.append({"umbral": thr, "dice_medio": float(np.mean(ds)), "dice_de": float(np.std(ds, ddof=1))})
        pd.DataFrame(thr_rows).round(4).to_csv(TAB / "threshold_sensitivity_25d.csv", index=False)


def cv_tables() -> pd.DataFrame | None:
    df = load_cv(("2d", "25d"))
    if df is None:
        return None
    metrics = ["dice", "iou", "sensibilidad", "precision", "hd95_px", "dice_L", "dice_R", "corte_acc"]
    summ = df.groupby(["modo", "variante"])[metrics].agg(["mean", "std"]).round(3)
    summ.to_csv(TAB / "summary_cv.csv")
    by_fold = df[df.variante == "post"].groupby(["modo", "fold"])["dice"].mean().unstack(0).round(3)
    by_fold.to_csv(TAB / "summary_cv_by_fold.csv")
    if df.modo.nunique() == 2:
        from scipy.stats import wilcoxon

        rows = []
        for var in ("cruda", "post"):
            a = df[(df.modo == "2d") & (df.variante == var)].set_index("caso")["dice"].reindex(CASES)
            b = df[(df.modo == "2.5d") & (df.variante == var)].set_index("caso")["dice"].reindex(CASES)
            st = wilcoxon(b, a)
            rows.append({"variante": var, "dice_2d": a.mean(), "dice_25d": b.mean(),
                         "dif_media": (b - a).mean(), "pacientes_25d_mejor": int((b > a).sum()),
                         "wilcoxon_W": st.statistic, "p_valor": st.pvalue})
        pd.DataFrame(rows).round(4).to_csv(TAB / "summary_2d_vs_25d.csv", index=False)
    return df


def fig_cv_dice(df: pd.DataFrame | None) -> None:
    if df is None:
        return
    d = df[df.variante == "post"]
    modes = [m for m in ("2d", "2.5d") if m in d.modo.unique()]
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    x = np.arange(len(CASES))
    vals = {m: d[d.modo == m].set_index("caso").reindex(CASES)["dice"].values for m in modes}
    if len(modes) == 2:
        for i in x:
            ax.plot([i - 0.12, i + 0.12], [vals["2d"][i], vals["2.5d"][i]], color=AXIS, lw=0.9, zorder=1)
    for m, dx in zip(modes, (-0.12, 0.12) if len(modes) == 2 else (0,)):
        ax.scatter(x + dx, vals[m], s=40, color=COL[m], edgecolor=INK if m == "2d" else "white", linewidth=0.6,
                   zorder=3, label=f"{NAME[m]}: {es(np.nanmean(vals[m]))} ± {es(np.nanstd(vals[m], ddof=1))}")
    ax.set_xticks(x, [c.replace("SIJ_", "P") for c in CASES])
    ax.set_ylim(0, 1)
    comma_axis(ax)
    ax.set_ylabel("Dice (prueba)")
    ax.set_xlabel("Paciente (cada uno evaluado en el fold donde no se usó para entrenar)")
    ax.legend(loc="lower left", fontsize=8, ncol=2)
    fig.tight_layout(pad=0.4)
    fig.savefig(FIG / "fig_cv_dice.png")
    plt.close(fig)


def error_by_position(tag: str = "25d") -> pd.DataFrame | None:
    """Dice por corte según la posición relativa dentro del rango articular (anterior/medio/posterior)
    y vóxeles predichos fuera de ese rango (falsos positivos de corte)."""
    from sij.metrics import dice
    from sij.train import postprocess

    rows = []
    for case in CASES:
        f = ROOT / "results" / "cv" / tag / f"pred_{case}.npz"
        if not f.exists():
            return None
        pred = postprocess(np.load(f)["prob"].astype(np.float32))
        ref = np.load(DATA / "masks_ref" / f"{case}.npy") > 0
        zs = np.where(ref.any(axis=(1, 2)))[0]
        z0, z1 = zs.min(), zs.max()
        for z in range(ref.shape[0]):
            if z0 <= z <= z1:
                pos = (z - z0) / max(z1 - z0, 1)
                tercio = "anterior" if pos < 1 / 3 else ("medio" if pos <= 2 / 3 else "posterior")
                rows.append({"caso": case, "z": z, "tercio": tercio, "dice": dice(pred[z], ref[z]),
                             "vox_fuera": 0})
            else:
                rows.append({"caso": case, "z": z, "tercio": "fuera del rango", "dice": np.nan,
                             "vox_fuera": int(pred[z].sum())})
    df = pd.DataFrame(rows)
    summ = df.groupby("tercio").agg(cortes=("z", "size"), dice_medio=("dice", "mean"),
                                    dice_mediana=("dice", "median"), vox_fuera=("vox_fuera", "sum")).round(3)
    summ.to_csv(TAB / f"error_by_position_{tag}.csv")
    return summ


def fig_unet_examples(df: pd.DataFrame | None, tag: str = "25d", mode: str = "2.5d") -> None:
    if df is None or mode not in df.modo.unique():
        return
    from sij.train import postprocess

    d = df[(df.modo == mode) & (df.variante == "post")].sort_values("dice")
    picks = [d.iloc[-1], d.iloc[len(d) // 2], d.iloc[0]]
    labels = ["Mejor", "Mediano", "Peor"]
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.6))
    for ax, row, lab in zip(axes, picks, labels):
        case = row.caso
        v = vol(case)
        ref = np.load(DATA / "masks_ref" / f"{case}.npy") > 0
        prob = np.load(ROOT / "results" / "cv" / tag / f"pred_{case}.npz")["prob"].astype(np.float32)
        pred = postprocess(prob)
        z = int(np.argmax(ref.sum(axis=(1, 2))))
        ax.imshow(v[z, 100:320, 40:360], cmap="gray", vmin=0, vmax=1)
        contour(ax, ref[z, 100:320, 40:360], COL["ref"])
        contour(ax, pred[z, 100:320, 40:360], COL[mode])
        ax.set_title(f"{lab}: {case.replace('SIJ_', 'P')} (Dice {es(row.dice)})", fontsize=8.5)
        ax.axis("off")
    handles = [plt.Line2D([], [], color=COL["ref"], lw=1.5, label=NAME["ref"]),
               plt.Line2D([], [], color=COL[mode], lw=1.5, label=NAME[mode])]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1), pad=0.4)
    fig.savefig(FIG / "fig_unet_examples.png")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig_dataset()
    fig_pipeline()
    fig_model_deploy()
    fig_slide_hero()
    fig_annotation_examples()
    fig_annotation_agreement()
    fig_learning_curves()
    fig_slide_curves()
    df = cv_tables()
    fig_cv_dice(df)
    fig_unet_examples(df)
    pos = error_by_position()
    if pos is not None:
        print(pos.to_string())
    extra_stats()
    for name in ("summary_ci.csv", "summary_ablation.csv", "threshold_sensitivity_25d.csv"):
        if (TAB / name).exists():
            print(f"--- {name}\n" + pd.read_csv(TAB / name).to_string(index=False))
    print("figuras en", FIG)
    for f in sorted(FIG.glob("fig_*.png")):
        print(" ", f.name)
    if (TAB / "summary_cv.csv").exists():
        print(pd.read_csv(TAB / "summary_cv.csv", header=[0, 1], index_col=[0, 1]).to_string())
    if (TAB / "summary_2d_vs_25d.csv").exists():
        print(json.dumps(pd.read_csv(TAB / "summary_2d_vs_25d.csv").to_dict("records"), indent=1))


if __name__ == "__main__":
    main()
