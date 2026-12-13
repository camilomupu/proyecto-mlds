"""Pruebas de la API de despliegue.

Las pruebas de la lógica usan un predictor falso (rápidas, sin TensorFlow). La de integración
usa el modelo real y se omite si no está en data/processed/ (p. ej. antes de ``dvc pull``).

    python -m pytest tests -q
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from eurosat_landuse.deployment.api import MODELO_POR_DEFECTO, Configuracion, create_app

RAIZ = Path(__file__).resolve().parents[1]
CLASES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
          "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]


class PredictorFalso:
    """Devuelve 'Forest' si la imagen es mayormente verde y 'SeaLake' si no."""

    clases = CLASES

    def __init__(self):
        self.lotes = []

    def predecir(self, lote: np.ndarray, top_k: int = 3) -> list[dict]:
        self.lotes.append(lote.shape)
        salida = []
        for img in lote:
            clase = "Forest" if img[..., 1].mean() > img[..., 2].mean() else "SeaLake"
            salida.append({"clase": clase, "probabilidad": 0.9, "top": [{"clase": clase, "probabilidad": 0.9}]})
        return salida


def png(color: tuple[int, int, int], lado: int = 64) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (lado, lado), color).save(buffer, format="PNG")
    return buffer.getvalue()


def cliente(predictor=None, **config) -> TestClient:
    cfg = Configuracion(ruta_modelo=Path("modelo_falso.keras"), **config)
    return TestClient(create_app(cfg, predictor or PredictorFalso()))


def test_health_e_info():
    with cliente() as c:
        assert c.get("/health").json()["estado"] == "ok"
        info = c.get("/info").json()
        assert info["clases"] == CLASES and info["metricas_prueba"] is None


def test_predice_varias_imagenes_en_un_solo_lote():
    predictor = PredictorFalso()
    with cliente(predictor) as c:
        archivos = [("files", ("verde.png", png((20, 120, 30)))), ("files", ("azul.png", png((10, 40, 160))))]
        r = c.post("/predict", files=archivos)
    assert r.status_code == 200
    cuerpo = r.json()
    assert [x["clase"] for x in cuerpo["resultados"]] == ["Forest", "SeaLake"]
    assert [x["archivo"] for x in cuerpo["resultados"]] == ["verde.png", "azul.png"]
    assert predictor.lotes == [(2, 64, 64, 3)]  # Una sola inferencia para toda la petición.


def test_redimensiona_imagenes_de_otro_tamano():
    with cliente() as c:
        r = c.post("/predict", files=[("files", ("grande.png", png((20, 120, 30), lado=200)))])
    resultado = r.json()["resultados"][0]
    assert resultado["redimensionada"] is True and resultado["tamano_original"] == [200, 200]


def test_rechaza_archivo_que_no_es_imagen():
    with cliente() as c:
        r = c.post("/predict", files=[("files", ("notas.txt", b"no soy una imagen"))])
    assert r.status_code == 415


def test_limites_de_cantidad_y_tamano():
    with cliente(max_archivos=2, max_bytes=500) as c:
        tres = [("files", (f"{i}.png", png((0, 100, 0)))) for i in range(3)]
        assert c.post("/predict", files=tres).status_code == 400
        ruido = Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8))
        buffer = io.BytesIO()
        ruido.save(buffer, format="PNG")  # PNG de ruido: mucho más de 500 bytes.
        assert c.post("/predict", files=[("files", ("ruido.png", buffer.getvalue()))]).status_code == 413


def test_clave_de_api_opcional():
    archivo = [("files", ("verde.png", png((20, 120, 30))))]
    with cliente(api_key="secreta") as c:
        assert c.post("/predict", files=archivo).status_code == 401
        assert c.post("/predict", files=archivo, headers={"X-API-Key": "otra"}).status_code == 401
        assert c.post("/predict", files=archivo, headers={"X-API-Key": "secreta"}).status_code == 200
        assert c.get("/health").status_code == 200  # El chequeo de salud no exige clave.


MODELO = RAIZ / MODELO_POR_DEFECTO
DATOS = RAIZ / "data/raw/EuroSAT_RGB"
PARTICION = RAIZ / "data/processed/eurosat_clean_split.csv"


@pytest.mark.skipif(not (MODELO.is_file() and DATOS.is_dir() and PARTICION.is_file()),
                    reason="Requiere el modelo final y los datos (dvc pull / scripts de preprocesamiento).")
def test_integracion_modelo_real_con_imagenes_de_prueba():
    """Clasifica 3 imágenes de prueba por clase con el modelo real a través de la API."""
    from eurosat_landuse.deployment.predictor import Predictor

    split = pd.read_csv(PARTICION)
    muestra = split[split["particion"] == "test"].groupby("clase").head(3)
    predictor = Predictor(MODELO)
    cfg = Configuracion(ruta_modelo=MODELO)
    with TestClient(create_app(cfg, predictor)) as c:
        archivos = [("files", (Path(r).name, (DATOS / r).read_bytes())) for r in muestra["ruta"]]
        cuerpo = c.post("/predict", files=archivos).json()
        info = c.get("/info").json()

    predichas = [x["clase"] for x in cuerpo["resultados"]]
    aciertos = np.mean(np.array(predichas) == muestra["clase"].to_numpy())
    assert cuerpo["n"] == 30 and aciertos >= 0.85
    for x in cuerpo["resultados"]:  # top-3 ordenado y coherente con la clase predicha.
        probs = [t["probabilidad"] for t in x["top"]]
        assert probs == sorted(probs, reverse=True) and sum(probs) <= 1.0001
        assert x["top"][0]["clase"] == x["clase"]
    assert info["metricas_prueba"]["exactitud"] == pytest.approx(
        json.loads(MODELO.with_name("metricas_prueba.json").read_text(encoding="utf-8"))["exactitud"], abs=1e-4)
