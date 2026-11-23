"""Graba un GIF animado de la app (respaldo de la demo para la presentación).

Abre la app, elige un ejemplo, recorre los cortes con el control deslizante y muestra el mapa de
probabilidad. Usa Playwright con el Microsoft Edge del sistema.
Salida: results/figures/app_demo.gif     Uso: python scripts/tools/record_app_gif.py
"""
from __future__ import annotations

import io
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
PORT = 7864
URL = f"http://127.0.0.1:{PORT}"
CLIP = {"x": 100, "y": 160, "width": 1240, "height": 845}
WIDTH = 960


def wait_server(timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(URL, timeout=2)
            return True
        except Exception:  # noqa: BLE001
            time.sleep(1)
    return False


def main() -> None:
    env = {**os.environ, "GRADIO_SERVER_PORT": str(PORT), "GRADIO_ANALYTICS_ENABLED": "False",
           "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.Popen([sys.executable, "app.py"], cwd=ROOT / "app", env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    frames: list[tuple[Image.Image, int]] = []

    def grab(page, ms: int) -> None:
        im = Image.open(io.BytesIO(page.screenshot(clip=CLIP))).convert("RGB")
        frames.append((im.resize((WIDTH, round(im.height * WIDTH / im.width)), Image.LANCZOS), ms))

    try:
        assert wait_server(), "la app no respondió"
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge", headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 1130})
            page.goto(URL, wait_until="domcontentloaded")
            page.get_by_role("button", name="2. Segmentar").wait_for(timeout=60_000)
            page.get_by_label("… o elige un caso de ejemplo").click()
            page.get_by_role("option", name="SIJ_6.nii.gz").click()
            expect(page.get_by_text("Resultado: SIJ_6.nii.gz")).to_be_visible(timeout=180_000)
            page.wait_for_timeout(1500)
            grab(page, 2200)
            slider = page.locator("input[type=range]").first
            start = int(slider.input_value())
            n = int(slider.get_attribute("max"))
            order = list(range(start + 1, n - 2)) + list(range(3, start + 1))
            for z in order:
                slider.fill(str(z))
                page.wait_for_timeout(700)
                grab(page, 450)
            page.get_by_label("Ver mapa de probabilidad (confianza de la red)").check()
            page.wait_for_timeout(1500)
            grab(page, 2600)
            browser.close()
    finally:
        proc.terminate()

    out = ROOT / "results" / "figures" / "app_demo.gif"
    ims = [f[0] for f in frames]
    pal = ims[0].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in ims]
    q[0].save(out, save_all=True, append_images=q[1:], duration=[f[1] for f in frames], loop=0, optimize=True)
    print(f"{out} ({len(frames)} cuadros, {out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
