"""Lectura y transformación de imágenes individuales (64x64 RGB)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def read_image(ruta: str | Path) -> np.ndarray:
    """Lee una imagen como arreglo uint8 de forma (alto, ancho, 3)."""
    with Image.open(ruta) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def to_float01(arr: np.ndarray) -> np.ndarray:
    """Escala de [0, 255] a [0, 1] (float32)."""
    return arr.astype(np.float32) / 255.0


def standardize(arr01: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Estandariza por canal: (x - media) / desviación. ``mean`` y ``std`` tienen forma (3,)."""
    return (arr01 - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)


def augment(arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Aumento de datos que conserva la clase: volteo horizontal/vertical y giro múltiplo de 90°.

    Es válido para imágenes satelitales porque no hay una orientación 'correcta' (vista cenital).
    """
    if rng.random() < 0.5:
        arr = arr[:, ::-1]
    if rng.random() < 0.5:
        arr = arr[::-1, :]
    return np.ascontiguousarray(np.rot90(arr, k=int(rng.integers(0, 4))))
