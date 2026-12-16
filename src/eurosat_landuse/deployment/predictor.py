"""Carga el modelo final y clasifica parches RGB; no depende de FastAPI para poder reutilizarse."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

LADO = 64  # Tamaño de los parches de EuroSAT (64 × 64 px, unos 10 m por píxel).


class ImagenInvalida(ValueError):
    """El archivo recibido no es una imagen legible."""


@dataclass(frozen=True)
class ImagenPreparada:
    pixeles: np.ndarray  # uint8, (64, 64, 3)
    tamano_original: tuple[int, int]

    @property
    def redimensionada(self) -> bool:
        return self.tamano_original != (LADO, LADO)


def preparar_imagen(contenido: bytes) -> ImagenPreparada:
    """Decodifica una imagen (JPEG, PNG, …) y la convierte en un parche RGB de 64 × 64.

    Si no mide 64 × 64 se redimensiona; el resultado lo indica porque el modelo se entrenó con
    parches de unos 10 m por píxel y otra escala puede reducir la confianza de la predicción.
    """
    try:
        with Image.open(io.BytesIO(contenido)) as img:
            img.load()
            original = img.size
            rgb = img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ImagenInvalida("No se pudo leer la imagen (formatos admitidos: JPEG, PNG, TIFF, BMP).") from exc
    if original != (LADO, LADO):
        rgb = rgb.resize((LADO, LADO), Image.BILINEAR)
    return ImagenPreparada(np.asarray(rgb, dtype=np.uint8), original)


class Predictor:
    """Envuelve el modelo ``.keras`` y su mapa de clases.

    El modelo incluye la ampliación y la normalización, así que recibe los píxeles tal cual.
    Se carga una sola vez y es de solo lectura, por lo que una instancia puede atender
    peticiones concurrentes y la API puede escalar replicando el proceso.
    """

    def __init__(self, ruta_modelo: str | Path, ruta_clases: str | Path | None = None):
        import keras  # Imports diferidos: TensorFlow tarda en cargar.
        import tensorflow as tf

        self.ruta_modelo = Path(ruta_modelo)
        if not self.ruta_modelo.is_file():
            raise FileNotFoundError(f"No existe el modelo {self.ruta_modelo}.")
        ruta_clases = Path(ruta_clases) if ruta_clases else self.ruta_modelo.with_name("class_mapping.json")
        mapa = json.loads(ruta_clases.read_text(encoding="utf-8"))
        self.clases = sorted(mapa, key=mapa.get)
        self.modelo = keras.saving.load_model(self.ruta_modelo, compile=False)
        salidas = self.modelo.output_shape[-1]
        if salidas != len(self.clases):
            raise ValueError(f"El modelo tiene {salidas} salidas y el mapa {len(self.clases)} clases.")
        # Grafo compilado con lote de tamaño variable: se traza una sola vez. Llamar al modelo en
        # modo eager recorre sus ~240 capas desde Python y multiplicaba la latencia por imagen.
        self._inferir = tf.function(
            lambda x: self.modelo(x, training=False),
            input_signature=[tf.TensorSpec([None, LADO, LADO, 3], tf.uint8)],
        )
        self.predecir(np.zeros((1, LADO, LADO, 3), dtype=np.uint8))  # Traza y calienta el grafo.

    def predecir(self, lote: np.ndarray, top_k: int = 3) -> list[dict]:
        """Clasifica un lote uint8 (n, 64, 64, 3) en una sola pasada del modelo."""
        if lote.ndim != 4 or lote.shape[1:] != (LADO, LADO, 3):
            raise ValueError(f"Se esperaba un lote (n, {LADO}, {LADO}, 3) y llegó {lote.shape}.")
        probabilidades = self._inferir(lote).numpy()
        resultados = []
        for fila in probabilidades:
            orden = np.argsort(fila)[::-1][:top_k]
            resultados.append({
                "clase": self.clases[orden[0]],
                "probabilidad": round(float(fila[orden[0]]), 4),
                "top": [{"clase": self.clases[i], "probabilidad": round(float(fila[i]), 4)} for i in orden],
            })
        return resultados
