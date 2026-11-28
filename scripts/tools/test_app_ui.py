"""Prueba funcional de la interfaz (Playwright + Microsoft Edge del sistema).

Recorre lo que haría un usuario final: analizar sin estudio, cargar un NIfTI, pulsar un caso de ejemplo,
cambiar de vista, navegar por los cortes, analizar un PNG de un corte y cargar un archivo no admitido.
Guarda capturas en la carpeta indicada.  Uso: python scripts/tools/test_app_ui.py <carpeta_salida>
"""
from __future__ import annotations

import os
import re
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
            analizar = page.get_by_role("button", name="Analizar estudio", exact=True)
            analizar.wait_for(timeout=60_000)
            upload = page.locator("input[type=file]").first
            img_src = lambda: page.locator("#visor img").first.get_attribute("src")  # noqa: E731

            # 0) pulsar Analizar sin estudio: indica qué hacer, no falla
            analizar.click()
            expect(page.get_by_text("Primero cargue un estudio")).to_be_visible(timeout=30_000)
            results.append("0 sin estudio: mensaje de orientación: OK")

            # 1) cargar un NIfTI y analizarlo
            upload.set_input_files(str(ROOT / "app" / "examples" / "SIJ_6.nii.gz"))
            page.wait_for_timeout(1200)
            analizar.click()
            expect(page.get_by_text("Resultado: SIJ_6.nii.gz")).to_be_visible(timeout=180_000)
            expect(page.get_by_text("Confianza media del modelo")).to_be_visible()
            expect(page.get_by_text("Lectura rápida")).to_be_visible()
            expect(page.get_by_role("button", name="Descargar resumen (imagen)")).to_be_visible()
            expect(page.get_by_role("button", name="Descargar máscara")).to_be_visible()
            page.screenshot(path=str(out / "1_nifti.png"))
            results.append("1 NIfTI cargado y analizado, con lectura rápida y descargas: OK")

            # 2) caso de ejemplo: se analiza al pulsarlo y reemplaza el archivo cargado
            page.get_by_role("button", name=re.compile(r"^Caso 3")).click()
            expect(page.get_by_text("Resultado: SIJ_9_400_400_22_2_.raw")).to_be_visible(timeout=180_000)
            expect(page.get_by_text("SIJ_6.nii.gz", exact=True)).to_have_count(0)
            page.screenshot(path=str(out / "2_ejemplo.png"))
            results.append("2 caso de ejemplo analizado al pulsarlo y archivo cargado reemplazado: OK")

            # 3) vistas del visor: mapa de confianza e imagen original cambian la imagen
            page.wait_for_timeout(1500)
            base = img_src()
            page.get_by_label("Mapa de confianza").check()
            page.wait_for_timeout(2500)
            page.screenshot(path=str(out / "3_confianza.png"))
            conf = img_src()
            page.get_by_label("Imagen original").check()
            page.wait_for_timeout(2500)
            orig = img_src()
            page.get_by_label("Articulación delimitada").check()
            page.wait_for_timeout(2500)
            ok = len({base, conf, orig}) == 3
            results.append("3 vistas (articulación, confianza, original): " + ("OK" if ok else "REVISAR"))

            # 4) navegación por cortes: los botones cambian el corte y su detalle
            cap = page.locator(".slice-cap b").first
            n0 = int(cap.inner_text().split()[1])
            page.get_by_role("button", name="Siguiente ▶").click()
            expect(cap).to_have_text(re.compile(rf"^Corte {n0 + 1} de"), timeout=30_000)
            page.get_by_role("button", name="◀ Anterior").click()
            expect(cap).to_have_text(re.compile(rf"^Corte {n0} de"), timeout=30_000)
            page.get_by_role("button", name="◀ Anterior").click()
            expect(cap).to_have_text(re.compile(rf"^Corte {n0 - 1} de"), timeout=30_000)
            page.get_by_role("button", name="★ Corte principal").click()
            expect(cap).to_have_text(re.compile(rf"^Corte {n0} de"), timeout=30_000)
            results.append(f"4 navegación por cortes (anterior, siguiente, más representativo = {n0}): OK")

            # 5) imagen PNG de un solo corte
            upload.set_input_files(str(png))
            page.wait_for_timeout(1200)
            analizar.click()
            expect(page.get_by_text("Resultado: SIJ_3_corte9.png")).to_be_visible(timeout=180_000)
            page.screenshot(path=str(out / "5_png.png"))
            txt = " ".join(page.locator(".kpi.cortes").first.inner_text().split())
            results.append(f"5 PNG de un corte: OK ({txt.strip()})")

            # 6) archivo que no es una imagen médica: mensaje claro en español, sin romper la interfaz
            bad = out / "informe.pdf"
            bad.write_bytes(b"%PDF-1.4 no es una resonancia")
            page.locator('button[aria-label="Limpiar"], button[aria-label="Clear"]').first.click()  # quitar el PNG
            upload.set_input_files(str(bad))
            page.wait_for_timeout(1200)
            analizar.click()
            expect(page.get_by_text("Este tipo de archivo no se puede analizar")).to_be_visible(timeout=60_000)
            page.screenshot(path=str(out / "6_archivo_invalido.png"))
            results.append("6 archivo no admitido: mensaje claro: OK")

            # 7) tras el error la app sigue funcionando
            page.get_by_role("button", name=re.compile(r"^Caso 1")).click()
            expect(page.get_by_text("Resultado: SIJ_3.nii.gz")).to_be_visible(timeout=180_000)
            results.append("7 la app sigue funcionando después de un error: OK")
            browser.close()
    finally:
        proc.terminate()
    print("\n".join(results))


if __name__ == "__main__":
    main()
