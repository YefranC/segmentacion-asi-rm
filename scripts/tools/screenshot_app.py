"""Levanta la app localmente, segmenta un ejemplo con Playwright (Microsoft Edge del sistema, sin
descargar navegadores) y guarda una captura en results/figures/fig_app.png.

Uso: python scripts/tools/screenshot_app.py [ejemplo]
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
PORT = 7861
URL = f"http://127.0.0.1:{PORT}"


def cards_clip(page, pad: int = 12) -> dict:
    """Recorte que abarca las dos tarjetas de la interfaz (estudio/hallazgos y visor)."""
    boxes = [b for b in (c.bounding_box() for c in page.locator(".card").all()) if b]
    x0, y0 = min(b["x"] for b in boxes) - pad, min(b["y"] for b in boxes) - pad
    x1 = max(b["x"] + b["width"] for b in boxes) + pad
    y1 = max(b["y"] + b["height"] for b in boxes) + pad
    return {"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0}


def wait_server(timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(URL, timeout=2)
            return True
        except Exception:
            time.sleep(1)
    return False


def main() -> None:
    example = sys.argv[1] if len(sys.argv) > 1 else "SIJ_6.nii.gz"
    env = {**os.environ, "GRADIO_SERVER_PORT": str(PORT), "GRADIO_ANALYTICS_ENABLED": "False",
           "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.Popen([sys.executable, "app.py"], cwd=ROOT / "app", env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        if not wait_server():
            raise RuntimeError("la app no respondió")
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge", headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 1900}, device_scale_factor=1.5)
            page.goto(URL + "/?__theme=light", wait_until="domcontentloaded")
            page.get_by_role("button", name="Analizar estudio", exact=True).wait_for(timeout=60_000)
            page.locator("input[type=file]").first.set_input_files(str(ROOT / "app" / "examples" / example))
            page.wait_for_timeout(1500)
            page.get_by_role("button", name="Analizar estudio", exact=True).click()
            page.get_by_text("Cortes con articulación").first.wait_for(timeout=180_000)
            page.wait_for_timeout(2500)
            out = ROOT / "results" / "figures" / "fig_app.png"
            page.screenshot(path=str(ROOT / "results" / "figures" / "fig_app_full.png"), full_page=False)
            # recorte del área interactiva (entrada, resumen, visor y gráfico) para el artículo
            page.screenshot(path=str(out), clip=cards_clip(page))
            browser.close()
        print(out)
    finally:
        proc.terminate()


if __name__ == "__main__":
    main()
