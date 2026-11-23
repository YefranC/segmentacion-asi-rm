"""Publica la carpeta app/ como un Space de Hugging Face (SDK Gradio, CPU gratuita).

Requisitos (una sola vez):
  1. Cuenta en https://huggingface.co y un token con permiso de escritura
     (https://huggingface.co/settings/tokens).
  2. Iniciar sesión en esta terminal:   .venv\\Scripts\\hf auth login
     (pega el token cuando lo pida; también sirve definir la variable de entorno HF_TOKEN).

Uso:
  python scripts/09_deploy_hf.py --space <usuario>/segmentacion-asi-rm

Crea el Space si no existe, sube app/ (sin __pycache__) e imprime la URL. El primer arranque del
Space tarda unos minutos mientras instala las dependencias.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space", required=True, help="identificador del Space: <usuario>/<nombre>")
    ap.add_argument("--private", action="store_true", help="crear el Space como privado")
    args = ap.parse_args()
    if "/" not in args.space:
        sys.exit("El identificador debe tener la forma <usuario>/<nombre>.")

    api = HfApi()
    try:
        user = api.whoami()["name"]
    except Exception:  # noqa: BLE001
        sys.exit("No hay sesión de Hugging Face: ejecute '.venv\\Scripts\\hf auth login' o defina HF_TOKEN.")

    api.create_repo(args.space, repo_type="space", space_sdk="gradio", private=args.private, exist_ok=True)
    api.upload_folder(folder_path=ROOT / "app", repo_id=args.space, repo_type="space",
                      ignore_patterns=["__pycache__/*", "*.pyc", ".DS_Store"],
                      commit_message="Despliegue de la app de segmentación de la articulación sacroilíaca")
    print(f"Subido como {user}. El Space se está construyendo en: https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
