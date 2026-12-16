"""API REST del clasificador de uso del suelo (FastAPI).

Ejecutar (desde la raíz del repositorio)::

    uvicorn eurosat_landuse.deployment.api:app --host 0.0.0.0 --port 8000

La documentación interactiva queda en http://localhost:8000/docs. Configuración por variables
de entorno (ver ``Configuracion``); ninguna es obligatoria para correr en local.
"""

from __future__ import annotations

import json
import os
import secrets
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, Request, Security, UploadFile, status
from fastapi.security import APIKeyHeader

from eurosat_landuse import __version__
from eurosat_landuse.deployment.predictor import ImagenInvalida, Predictor, preparar_imagen

MODELO_POR_DEFECTO = Path("data/processed/transferencia_keras/transferencia_efficientnetb0.keras")


@dataclass(frozen=True)
class Configuracion:
    """Valores leídos de variables de entorno al arrancar."""

    ruta_modelo: Path = field(default_factory=lambda: Path(os.getenv("EUROSAT_MODEL_PATH", MODELO_POR_DEFECTO)))
    ruta_clases: str | None = field(default_factory=lambda: os.getenv("EUROSAT_CLASSES_PATH"))
    version_modelo: str = field(default_factory=lambda: os.getenv("EUROSAT_MODEL_VERSION", "1"))
    api_key: str | None = field(default_factory=lambda: os.getenv("EUROSAT_API_KEY") or None)
    max_archivos: int = field(default_factory=lambda: int(os.getenv("EUROSAT_MAX_FILES", "32")))
    max_bytes: int = field(default_factory=lambda: int(os.getenv("EUROSAT_MAX_BYTES", str(2 * 1024 * 1024))))


def _metricas_prueba(ruta_modelo: Path) -> dict | None:
    """Resume metricas_prueba.json si está junto al modelo."""
    ruta = ruta_modelo.with_name("metricas_prueba.json")
    if not ruta.is_file():
        return None
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    return {"exactitud": round(datos["exactitud"], 4), "f1_macro": round(datos["f1_macro"], 4),
            "n_imagenes": datos.get("n_test")}


def create_app(config: Configuracion | None = None, predictor: Predictor | None = None) -> FastAPI:
    """Crea la aplicación. ``predictor`` permite inyectar un modelo (útil en pruebas)."""
    config = config or Configuracion()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # El modelo se carga una vez por proceso, antes de aceptar peticiones.
        app.state.predictor = predictor or Predictor(config.ruta_modelo, config.ruta_clases)
        app.state.metricas = _metricas_prueba(config.ruta_modelo)
        yield

    app = FastAPI(
        title="Clasificador de uso del suelo EuroSAT",
        version=__version__,
        description="Clasifica parches satelitales RGB de 64 × 64 px (Sentinel-2) en 10 clases de uso del suelo.",
        lifespan=lifespan,
    )
    encabezado = APIKeyHeader(name="X-API-Key", auto_error=False)

    def verificar_clave(clave: str | None = Security(encabezado)) -> None:
        """Si EUROSAT_API_KEY está definida, exige el encabezado X-API-Key con ese valor."""
        if config.api_key and not (clave and secrets.compare_digest(clave, config.api_key)):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Falta la clave X-API-Key o no es válida.")

    @app.get("/health", summary="Estado del servicio")
    def health() -> dict:
        return {"estado": "ok", "modelo": config.ruta_modelo.name, "version_modelo": config.version_modelo}

    @app.get("/info", summary="Clases, entrada esperada y métricas del modelo")
    def info(request: Request) -> dict:
        return {
            "modelo": config.ruta_modelo.name,
            "version_modelo": config.version_modelo,
            "clases": request.app.state.predictor.clases,
            "entrada": {"formato": "imagen RGB (JPEG, PNG, TIFF o BMP)", "tamano": "64 x 64 px (otros tamaños se redimensionan)",
                        "max_archivos": config.max_archivos, "max_bytes_por_archivo": config.max_bytes},
            "metricas_prueba": request.app.state.metricas,
        }

    @app.post("/predict", summary="Clasifica una o varias imágenes", dependencies=[Depends(verificar_clave)])
    def predict(request: Request, files: list[UploadFile] = File(..., description="Imágenes a clasificar")) -> dict:
        # Función síncrona: FastAPI la ejecuta en su grupo de hilos y no bloquea el bucle de eventos.
        if len(files) > config.max_archivos:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Máximo {config.max_archivos} imágenes por petición.")
        inicio = time.perf_counter()
        preparadas = []
        for archivo in files:
            contenido = archivo.file.read(config.max_bytes + 1)
            if len(contenido) > config.max_bytes:
                raise HTTPException(413,  # Contenido demasiado grande (el nombre de la constante cambia entre versiones).
                                    f"{archivo.filename}: supera {config.max_bytes} bytes.")
            try:
                preparadas.append(preparar_imagen(contenido))
            except ImagenInvalida as exc:
                raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, f"{archivo.filename}: {exc}") from exc

        # Todas las imágenes de la petición pasan juntas por el modelo (una sola inferencia).
        lote = np.stack([p.pixeles for p in preparadas])
        predicciones = request.app.state.predictor.predecir(lote)
        resultados = [
            {"archivo": archivo.filename, **pred, "redimensionada": prep.redimensionada,
             "tamano_original": list(prep.tamano_original)}
            for archivo, prep, pred in zip(files, preparadas, predicciones)
        ]
        return {"n": len(resultados), "milisegundos": round((time.perf_counter() - inicio) * 1000, 1),
                "version_modelo": config.version_modelo, "resultados": resultados}

    return app


# Importar el módulo no carga el modelo: eso ocurre en ``lifespan`` cuando arranca el servidor.
app = create_app()
