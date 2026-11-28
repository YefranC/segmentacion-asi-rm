"""Entradas de la app: los archivos válidos se leen y los inválidos producen un mensaje claro para el usuario
(ValueError en español), nunca un error técnico sin explicar.

Uso:  python -m pytest tests -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

import sij_infer as app  # noqa: E402

EXAMPLES = ROOT / "app" / "examples"


@pytest.fixture(scope="module")
def seg() -> app.SIJSegmenter:
    return app.SIJSegmenter(ROOT / "app" / "model")


def _img(shape=(200, 200)) -> np.ndarray:
    return np.random.default_rng(0).integers(0, 255, size=shape).astype(np.uint8)


# --- archivos válidos ----------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(p.name for p in EXAMPLES.iterdir()))
def test_ejemplos_se_leen(name):
    vol = app.load_volume(EXAMPLES / name)
    assert vol.data.ndim == 3 and vol.data.dtype == np.float32


@pytest.mark.parametrize("ext,channels", [(".png", 1), (".png", 3), (".png", 4), (".jpg", 3)])
def test_imagen_de_un_corte(tmp_path, ext, channels):
    img = _img() if channels == 1 else np.dstack([_img()] * channels)
    f = tmp_path / f"corte{ext}"
    cv2.imwrite(str(f), img)
    assert app.load_volume(f).data.shape == (1, 200, 200)


def test_nifti_4d_y_valores_no_finitos(tmp_path):
    arr = np.random.default_rng(1).random((80, 80, 6, 2)).astype(np.float32)
    arr[0, 0, 0, 0] = np.nan
    f = tmp_path / "vol4d.nii.gz"
    nib.save(nib.Nifti1Image(arr, np.eye(4)), str(f))
    vol = app.load_volume(f)
    assert vol.data.shape == (6, 80, 80) and np.isfinite(vol.data).all()


def test_nifti_con_espaciado_da_volumen_en_mm3(tmp_path, seg):
    src = nib.load(str(EXAMPLES / "SIJ_3.nii.gz"))
    f = tmp_path / "con_espaciado.nii.gz"
    nib.save(nib.Nifti1Image(np.asarray(src.dataobj), np.diag([0.8, 0.8, 4.0, 1.0])), str(f))
    vol = app.load_volume(f)
    assert vol.spacing == pytest.approx((0.8, 0.8, 4.0))
    st = seg.segment(vol)["stats"]
    assert st["volumen_mm3"]["total"] == pytest.approx(st["voxeles_total"] * 0.8 * 0.8 * 4.0)


def test_npz_con_cualquier_clave(tmp_path):
    f = tmp_path / "v.npz"
    np.savez(f, datos=np.random.default_rng(2).random((5, 90, 90)))
    assert app.load_volume(f).data.shape == (5, 90, 90)


# --- archivos inválidos: mensaje claro -----------------------------------------------------------

def _raises(path, fragment: str):
    with pytest.raises(ValueError) as e:
        app.load_volume(path)
    assert fragment.lower() in str(e.value).lower(), str(e.value)


def test_formato_no_admitido(tmp_path):
    f = tmp_path / "informe.pdf"
    f.write_bytes(b"%PDF-1.4")
    _raises(f, "Formatos admitidos")


def test_dicom_explica_como_convertir(tmp_path):
    f = tmp_path / "IM0001.dcm"
    f.write_bytes(b"\0" * 200)
    _raises(f, "DICOM")


def test_raw_con_nombre_incorrecto(tmp_path):
    f = tmp_path / "estudio.raw"
    f.write_bytes(b"\0" * 100)
    _raises(f, "nombre")


def test_raw_incompleto(tmp_path):
    f = tmp_path / "SIJ_1_400_400_18_2_.raw"
    f.write_bytes(b"\0" * 1000)
    _raises(f, "no coincide")


def test_nifti_danado(tmp_path):
    f = tmp_path / "roto.nii.gz"
    f.write_bytes(b"esto no es un nifti")
    _raises(f, "NIfTI")


def test_gz_que_no_es_nifti(tmp_path):
    f = tmp_path / "datos.tar.gz"
    f.write_bytes(b"\x1f\x8b")
    _raises(f, "no es un NIfTI")


def test_imagen_danada(tmp_path):
    f = tmp_path / "rota.png"
    f.write_bytes(b"no es una imagen")
    _raises(f, "imagen")


def test_imagen_vacia(tmp_path):
    f = tmp_path / "negra.png"
    cv2.imwrite(str(f), np.zeros((200, 200), np.uint8))
    _raises(f, "vacía")


def test_imagen_demasiado_pequena(tmp_path):
    f = tmp_path / "mini.png"
    cv2.imwrite(str(f), _img((20, 20)))
    _raises(f, "pequeña")


# --- resultados para el usuario ------------------------------------------------------------------

def test_confianza_por_corte_y_hoja_resumen(seg):
    vol = app.load_volume(EXAMPLES / "SIJ_6.nii.gz")
    res = seg.segment(vol)
    st, labels = res["stats"], res["labels"]
    conf = st["confianza_corte"]
    assert len(conf) == labels.shape[0]
    for z, c in enumerate(conf):  # hay confianza exactamente en los cortes con articulación
        assert (c is None) == (not labels[z].any())
        assert c is None or 0.5 <= c <= 1.0
    assert all(conf[z] < app.CONF_BAJA for z in st["cortes_revisar"])
    sheet = app.summary_sheet(res["vol01"], labels, vol.name, st)
    assert sheet.ndim == 3 and sheet.shape[2] == 3 and sheet.dtype == np.uint8


def test_imagen_sin_articulacion_no_falla(seg):
    """Una imagen cualquiera (ruido) se procesa sin errores y sin región o con avisos, pero nunca rompe."""
    vol = app.validate_volume(app.Volume(np.random.default_rng(3).random((1, 256, 256)).astype(np.float32),
                                         None, "ruido.png"))
    res = seg.segment(vol)
    sheet = app.summary_sheet(res["vol01"], res["labels"], vol.name, res["stats"])
    assert sheet.shape[2] == 3
