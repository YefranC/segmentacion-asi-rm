"""Descarga los 9 volúmenes de articulación sacroilíaca (SIJ) del dataset público
"Knee and sacroiliac joints MRI scans" (Gut, 2022; Mendeley Data; CC BY 4.0).

Solo usa la biblioteca estándar. Verifica tamaño y SHA-256 de cada archivo contra
los metadatos publicados por la API pública de Mendeley Data.

Uso:
    python scripts/01_download_data.py            # descarga en data/raw/
    python scripts/01_download_data.py --force    # vuelve a descargar todo
"""
from __future__ import annotations

import argparse
import hashlib
import json
import socket
import sys
import time
import urllib.request
from pathlib import Path

# Preferir IPv4: en algunas redes la ruta IPv6 hacia S3 no responde y urllib espera
# el timeout completo por cada dirección antes de intentar IPv4.
_getaddrinfo = socket.getaddrinfo


def _prefer_ipv4(*args, **kwargs):
    res = _getaddrinfo(*args, **kwargs)
    v4 = [r for r in res if r[0] == socket.AF_INET]
    return v4 or res


socket.getaddrinfo = _prefer_ipv4

DATASET_ID = "425fcppvkn"
API_URL = f"https://data.mendeley.com/public-api/datasets/{DATASET_ID}"
USER_AGENT = "sij-segmentation-course-project/1.0"
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"


def http_get(url: str, retries: int = 4) -> bytes:
    """GET con lectura por bloques, timeout por operación y reintentos."""
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as resp:
                chunks = []
                for chunk in iter(lambda: resp.read(1 << 16), b""):
                    chunks.append(chunk)
                return b"".join(chunks)
        except Exception as err:  # noqa: BLE001 - reintentar cualquier fallo de red
            last_err = err
            print(f"(reintento {attempt}/{retries}: {err})", end=" ", flush=True)
    raise RuntimeError(f"No se pudo descargar {url}") from last_err


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_metadata(retries: int = 4, pause_s: float = 3.0) -> dict:
    """Metadatos del dataset (lista de archivos, tamaños, SHA-256 y enlaces de descarga).

    La API de Mendeley a veces responde con un cuerpo de error (p. ej. «dataset not found») aunque el dataset
    exista. Por eso se reintenta, solo se guarda una respuesta válida y, si la API sigue fallando, se usa la copia
    guardada en data/raw/dataset_metadata.json (los enlaces de descarga directa siguen funcionando)."""
    cache = RAW_DIR / "dataset_metadata.json"
    problem = ""
    for attempt in range(1, retries + 1):
        try:
            meta = json.loads(http_get(API_URL))
            if isinstance(meta, dict) and meta.get("files"):
                if not cache.exists():  # la copia versionada sirve de respaldo; no se reescribe en cada ejecución
                    cache.write_text(json.dumps(meta, indent=1), encoding="utf-8")
                return meta
            problem = str(meta.get("error", meta) if isinstance(meta, dict) else meta)[:200]
        except Exception as err:  # noqa: BLE001 - red caída o respuesta que no es JSON
            problem = str(err)
        print(f"La API de Mendeley no devolvió la lista de archivos (intento {attempt}/{retries}): {problem}")
        if attempt < retries:
            time.sleep(pause_s)
    if cache.exists():
        try:
            meta = json.loads(cache.read_text(encoding="utf-8"))
        except ValueError:
            meta = {}
        if isinstance(meta, dict) and meta.get("files"):
            print(f"Se usan los metadatos guardados en {cache.relative_to(ROOT)}.")
            return meta
    raise SystemExit("No se pudieron obtener los metadatos del dataset. Vuelva a intentarlo en unos minutos; si "
                     f"persiste, compruebe que el dataset siga publicado en https://data.mendeley.com/datasets/{DATASET_ID}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-descargar aunque exista")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    meta = load_metadata()

    sij_files = sorted(
        (f for f in meta["files"] if f["filename"].startswith("SIJ_")),
        key=lambda f: int(f["filename"].split("_")[1]),
    )
    print(f"Dataset: {meta['name']} (v{meta['version']}) - licencia: {meta['data_licence']['short_name']}")
    print(f"Volúmenes SIJ encontrados: {len(sij_files)}")

    ok = True
    for f in sij_files:
        name = f["filename"]
        cd = f["content_details"]
        dest = RAW_DIR / name
        if dest.exists() and not args.force and dest.stat().st_size == cd["size"] \
                and sha256_of(dest) == cd["sha256_hash"]:
            print(f"  [ok]  {name} (ya existe, verificado)")
            continue
        print(f"  [get] {name} ({cd['size'] / 1e6:.1f} MB) ...", end=" ", flush=True)
        data = http_get(cd["download_url"])
        dest.write_bytes(data)
        size_ok = dest.stat().st_size == cd["size"]
        hash_ok = sha256_of(dest) == cd["sha256_hash"]
        print("verificado" if (size_ok and hash_ok) else f"ERROR (size_ok={size_ok}, sha_ok={hash_ok})")
        ok &= size_ok and hash_ok

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
