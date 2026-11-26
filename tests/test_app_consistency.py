"""La app (app/sij_infer.py) duplica a propósito parte de src/sij para poder desplegarse sola.
Estas pruebas verifican que ambas implementaciones sigan dando lo mismo y cubren la lógica propia de la app.

Uso:  python -m pytest tests -q
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

import sij_infer as app  # noqa: E402
from sij import io as sio  # noqa: E402
from sij.data import predict_volume, stack_slices  # noqa: E402
from sij.train import postprocess  # noqa: E402

EXAMPLE = ROOT / "app" / "examples" / "SIJ_3.nii.gz"


@pytest.fixture(scope="module")
def seg() -> app.SIJSegmenter:
    return app.SIJSegmenter(ROOT / "app" / "model")


@pytest.fixture(scope="module")
def vol01() -> np.ndarray:
    return app.normalize(app.load_volume(EXAMPLE).data)


# --- equivalencia con el pipeline --------------------------------------------------------------

def test_normalizacion_igual_al_pipeline():
    rng = np.random.default_rng(0)
    vol = rng.integers(0, 4000, size=(6, 40, 40)).astype(np.uint16)
    np.testing.assert_allclose(app.normalize(vol.astype(np.float32)), sio.normalize_volume(vol), atol=1e-6)


def test_lectura_raw_igual_al_pipeline():
    raw = next((ROOT / "app" / "examples").glob("SIJ_*_.raw"))
    a = app.load_volume(raw).data
    b, _ = sio.read_raw_volume(raw)
    np.testing.assert_array_equal(a, b.astype(np.float32))


def test_apilado_25d_igual_al_pipeline(seg, vol01):
    n = vol01.shape[0]
    for z in (0, 1, n // 2, n - 1):  # incluye los bordes, donde se replica el corte
        np.testing.assert_array_equal(seg._stack(vol01, z), stack_slices(vol01, z, seg.cfg["mode"]))


def test_postproceso_igual_al_pipeline(seg):
    rng = np.random.default_rng(1)
    prob = ndi_smooth(rng.random((10, 64, 64)).astype(np.float32))
    pp = seg.cfg["postprocess"]
    expected = postprocess(prob, thr=seg.cfg["threshold"], min_vox=pp["min_vox"], keep=pp["keep"])
    np.testing.assert_array_equal(seg.postprocess(prob), expected)


def test_prediccion_igual_al_pipeline(seg, vol01):
    """Con un solo modelo del ensamble, la app y predict_volume (usado en la validación cruzada) coinciden."""
    one = copy.copy(seg)
    one.models = seg.models[:1]
    a = one.predict_prob(vol01)
    b = predict_volume(seg.models[0], vol01, seg.cfg["mode"], seg.cfg["size"])
    np.testing.assert_allclose(a, b, atol=1e-5)


# --- lógica propia de la app -------------------------------------------------------------------

def test_lados_por_componente_completa():
    m = np.zeros((3, 20, 40), bool)
    m[:, 5:15, 8:22] = True    # cruza la línea media (x = 19,5) pero su centroide está a la izquierda
    m[:, 5:15, 30:36] = True   # componente derecha
    lab = app.split_sides(m)
    assert set(np.unique(lab[:, 5:15, 8:22])) == {1}
    assert set(np.unique(lab[:, 5:15, 30:36])) == {2}
    assert ((lab > 0) == m).all()


def test_lados_mascara_vacia():
    assert not app.split_sides(np.zeros((2, 10, 10), bool)).any()


@pytest.mark.parametrize("shape,n_avisos", [
    ((20, 400, 400), 0),   # como el entrenamiento
    ((1, 400, 400), 0),    # imagen 2D
    ((400, 400, 20), 1),   # NIfTI en otra orientación
    ((120, 400, 400), 1),  # demasiados cortes
    ((20, 400, 200), 1),   # cortes no cuadrados
])
def test_avisos_de_geometria(shape, n_avisos):
    assert len(app.check_volume(np.zeros(shape, np.float32))) == n_avisos


def test_segmentacion_ejemplo(seg):
    res = seg.segment(app.load_volume(EXAMPLE))
    labels = res["labels"]
    assert set(np.unique(labels)) <= {0, 1, 2}
    assert (labels == 1).any() and (labels == 2).any(), "se esperan ambas articulaciones en el ejemplo"
    assert res["stats"]["avisos"] == []
    # la izquierda de la imagen queda en la mitad izquierda y la derecha en la derecha
    xs = np.nonzero(labels)[2]
    mid = labels.shape[2] / 2
    assert np.nonzero(labels == 1)[2].mean() < mid < np.nonzero(labels == 2)[2].mean()
    assert len(xs) == res["stats"]["voxeles_total"]


def ndi_smooth(x: np.ndarray) -> np.ndarray:
    """Probabilidades con estructura espacial (manchas), para que el postproceso tenga componentes."""
    from scipy import ndimage as ndi

    return ndi.gaussian_filter(x, sigma=2) * 3 - 1
