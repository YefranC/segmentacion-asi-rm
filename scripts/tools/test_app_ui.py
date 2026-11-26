"""Prueba funcional de la interfaz (Playwright + Microsoft Edge del sistema).

Verifica: (1) subir un NIfTI y segmentar, (2) elegir un ejemplo lo procesa solo y reemplaza el archivo
subido, (3) el mapa de probabilidad cambia la imagen, (4) un PNG de un solo corte también funciona.
Guarda capturas en la carpeta indicada.  Uso: python scripts/tools/test_app_ui.py <carpeta_salida>
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
PORT = 7863
URL = f"http://127.0.0.1:{PORT}"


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
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results" / "logs" / "ui_test")
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT / "app"))
    from sij_infer import load_volume, normalize  # el ejemplo de la app, sin depender de data/volumes

    vol = normalize(load_volume(ROOT / "app" / "examples" / "SIJ_3.nii.gz").data)
    png = out / "SIJ_3_corte9.png"
    Image.fromarray((vol[9] * 255).astype(np.uint8)).save(png)

    env = {**os.environ, "GRADIO_SERVER_PORT": str(PORT), "GRADIO_ANALYTICS_ENABLED": "False",
           "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.Popen([sys.executable, "app.py"], cwd=ROOT / "app", env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    results = []
    try:
        assert wait_server(), "la app no respondió"
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge", headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 1130})
            page.goto(URL + "/?__theme=light", wait_until="domcontentloaded")
            page.get_by_role("button", name="Segmentar", exact=True).wait_for(timeout=60_000)

            # 1) subir NIfTI y segmentar
            page.locator("input[type=file]").first.set_input_files(str(ROOT / "app" / "examples" / "SIJ_6.nii.gz"))
            page.wait_for_timeout(1200)
            page.get_by_role("button", name="Segmentar", exact=True).click()
            expect(page.get_by_text("Resultado: SIJ_6.nii.gz")).to_be_visible(timeout=180_000)
            expect(page.get_by_text("Confianza media de la red")).to_be_visible()
            page.screenshot(path=str(out / "1_nifti.png"))
            results.append("1 NIfTI subido y segmentado: OK")

            # 2) elegir ejemplo: debe procesarse solo y limpiar el archivo subido
            page.get_by_label("… o elija un caso de ejemplo").click()
            page.get_by_role("option", name="SIJ_9_400_400_22_2_.raw").click()
            expect(page.get_by_text("Resultado: SIJ_9_400_400_22_2_.raw")).to_be_visible(timeout=180_000)
            expect(page.get_by_text("SIJ_6.nii.gz", exact=True)).to_have_count(0)
            page.screenshot(path=str(out / "2_ejemplo.png"))
            results.append("2 ejemplo procesado al elegirlo y archivo subido reemplazado: OK")

            # 3) mapa de probabilidad
            before = page.locator("img").nth(0).get_attribute("src")
            page.get_by_label("Ver mapa de probabilidad (confianza de la red)").check()
            page.wait_for_timeout(2500)
            page.screenshot(path=str(out / "3_probabilidad.png"))
            after = page.locator("img").nth(0).get_attribute("src")
            results.append("3 mapa de probabilidad: " + ("OK (imagen cambió)" if before != after else "REVISAR"))
            page.get_by_label("Ver mapa de probabilidad (confianza de la red)").uncheck()

            # 4) PNG de un solo corte
            page.locator("input[type=file]").first.set_input_files(str(png))
            page.wait_for_timeout(1200)
            page.get_by_role("button", name="Segmentar", exact=True).click()
            expect(page.get_by_text("Resultado: SIJ_3_corte9.png")).to_be_visible(timeout=180_000)
            page.screenshot(path=str(out / "4_png.png"))
            txt = " ".join(page.locator(".kpi.cortes").first.inner_text().split())
            results.append(f"4 PNG de un corte: OK ({txt.strip()})")
            browser.close()
    finally:
        proc.terminate()
    print("\n".join(results))


if __name__ == "__main__":
    main()
