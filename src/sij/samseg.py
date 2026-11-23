"""Máscaras iniciales con modelos fundacionales guiados por prompts (SAM y MedSAM).

Se usan las implementaciones de Hugging Face ``transformers`` (``SamModel``):
    SAM ViT-B     facebook/sam-vit-base              (Kirillov et al., 2023)
    MedSAM ViT-B  flaviagiammarino/medsam-vit-base   (Ma et al., 2024)

Nota sobre MedSAM: el port ``flaviagiammarino/medsam-vit-base`` reproduce el checkpoint
oficial ``medsam_vit_b`` (julio 2023) con el preprocesamiento original de MedSAM
(reescalado a [0, 1] sin normalización de ImageNet, interpolación bicúbica). El repo
``wanglab/medsam-vit-base`` contiene pesos distintos y normalización de ImageNet, por lo
que no se usa.

El embedding de imagen (la parte costosa, ~1-3 s/corte en CPU) se calcula una vez por
corte y se reutiliza para todas las cajas/puntos de ese corte.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

MODELS = {
    "sam": "facebook/sam-vit-base",
    "medsam": "flaviagiammarino/medsam-vit-base",
}


@dataclass
class SliceEmbedding:
    emb: torch.Tensor           # (1, 256, 64, 64)
    original_size: torch.Tensor  # (1, 2)
    reshaped_size: torch.Tensor  # (1, 2)
    rgb: np.ndarray             # imagen uint8 (H, W, 3) usada para el embedding


class PromptSegmenter:
    def __init__(self, name: str = "medsam", device: str | None = None, threads: int | None = None):
        from transformers import SamModel, SamProcessor

        if threads:
            torch.set_num_threads(threads)
        self.name = name
        self.model_id = MODELS.get(name, name)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SamModel.from_pretrained(self.model_id).to(self.device).eval()
        self.processor = SamProcessor.from_pretrained(self.model_id)

    @staticmethod
    def to_rgb(slice01: np.ndarray) -> np.ndarray:
        """Corte normalizado [0,1] -> uint8 RGB (gris replicado), como en MedSAM."""
        s = slice01.astype(np.float32)
        lo, hi = float(s.min()), float(s.max())
        s = (s - lo) / max(hi - lo, 1e-6)
        u8 = np.clip(s * 255.0 + 0.5, 0, 255).astype(np.uint8)
        return np.stack([u8] * 3, axis=-1)

    @torch.no_grad()
    def embed(self, slice01: np.ndarray) -> SliceEmbedding:
        rgb = self.to_rgb(slice01)
        inputs = self.processor(images=rgb, return_tensors="pt")
        emb = self.model.get_image_embeddings(inputs["pixel_values"].to(self.device))
        return SliceEmbedding(emb, inputs["original_sizes"], inputs["reshaped_input_sizes"], rgb)

    def embed_cached(self, vol01: np.ndarray, case: str, z: int, cache_dir) -> SliceEmbedding:
        """Embedding del corte z, leído de ``cache_dir`` si ya fue calculado."""
        from pathlib import Path

        f = Path(cache_dir) / f"{case}_z{z:02d}.pt"
        if f.exists():
            d = torch.load(f, weights_only=True)
            return SliceEmbedding(d["emb"].float().to(self.device), d["orig"], d["resh"], self.to_rgb(vol01[z]))
        se = self.embed(vol01[z])
        f.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"emb": se.emb.half().cpu(), "orig": se.original_size, "resh": se.reshaped_size}, f)
        return se

    @torch.no_grad()
    def predict_points(self, se: SliceEmbedding, points: list[list[float]], multimask: bool = True) -> np.ndarray:
        """Probabilidades (n_puntos, H, W): una máscara por clic positivo [x, y].

        multimask=True: se piden las 3 máscaras candidatas y se conserva la de mayor IoU predicho por el
        propio modelo (uso estándar de SAM con un solo punto, que es una indicación ambigua).
        multimask=False: salida única (el modo con el que se ajustó MedSAM).
        """
        if not points:
            h, w = se.rgb.shape[:2]
            return np.zeros((0, h, w), dtype=np.float32)
        inputs = self.processor(images=se.rgb, input_points=[[[p] for p in points]],
                                input_labels=[[[1] for _ in points]], return_tensors="pt")
        out = self.model(image_embeddings=se.emb, input_points=inputs["input_points"].to(self.device),
                         input_labels=inputs["input_labels"].to(self.device), multimask_output=multimask)
        masks = self.processor.image_processor.post_process_masks(
            out.pred_masks.cpu(), se.original_size, se.reshaped_size, binarize=False
        )[0]  # (n_puntos, 3 ó 1, H, W) logits
        if multimask:
            best = out.iou_scores[0].argmax(-1).cpu()
            sel = masks[torch.arange(len(points)), best]
        else:
            sel = masks[:, 0]
        return torch.sigmoid(sel).numpy().astype(np.float32)

    @torch.no_grad()
    def predict(self, se: SliceEmbedding, boxes: list[list[float]],
                points: list[list[list[float]]] | None = None,
                labels: list[list[int]] | None = None) -> np.ndarray:
        """Probabilidades (n_cajas, H, W) para cada caja [x0,y0,x1,y1] en píxeles originales.

        points/labels (opcional): por caja, lista de puntos [x, y] con etiqueta 1 (positivo)
        o 0 (negativo), para refinar la máscara.
        """
        if not boxes:
            h, w = se.rgb.shape[:2]
            return np.zeros((0, h, w), dtype=np.float32)
        kwargs = {"input_boxes": [boxes]}
        if points is not None:
            kwargs["input_points"] = [points]
            kwargs["input_labels"] = [labels]
        inputs = self.processor(images=se.rgb, return_tensors="pt", **kwargs)
        model_kwargs = {k: v.to(self.device) for k, v in inputs.items()
                        if k in ("input_boxes", "input_points", "input_labels")}
        out = self.model(image_embeddings=se.emb, multimask_output=False, **model_kwargs)
        masks = self.processor.image_processor.post_process_masks(
            out.pred_masks.cpu(), se.original_size, se.reshaped_size, binarize=False
        )[0]  # (n_cajas, 1, H, W) logits
        return torch.sigmoid(masks[:, 0]).numpy().astype(np.float32)
