"""Renderiza las páginas de un PDF a PNG (para revisión visual). Uso: render_pdf.py doc.pdf outdir [dpi]"""
import sys
from pathlib import Path

import pymupdf

pdf, out = Path(sys.argv[1]), Path(sys.argv[2])
dpi = int(sys.argv[3]) if len(sys.argv) > 3 else 80
out.mkdir(parents=True, exist_ok=True)
doc = pymupdf.open(pdf)
for i, page in enumerate(doc, 1):
    page.get_pixmap(dpi=dpi).save(out / f"page-{i:02d}.png")
print(f"{len(doc)} páginas -> {out}")
