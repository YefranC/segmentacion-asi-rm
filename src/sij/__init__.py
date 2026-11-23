"""Pipeline de segmentación de la articulación sacroilíaca (ASI) en RM.

Módulos:
    io        lectura de volúmenes .raw, normalización y exportación NIfTI
    viz       montajes y superposiciones para revisión visual
    prompts   cajas delimitadoras por corte (interpolación entre cortes clave)
    samseg    generación de máscaras iniciales con SAM / MedSAM
    metrics   Dice, IoU, HD95, sensibilidad, precisión
    data      dataset 2D / 2.5D por corte para la U-Net
    model     construcción de la U-Net (segmentation_models_pytorch)
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
