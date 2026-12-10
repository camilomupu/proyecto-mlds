"""Extracción de características descriptivas por imagen (una fila por imagen)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.color import rgb2gray
from skimage.feature import hog

from eurosat_landuse.preprocessing.images import read_image

FEATURES = [
    "media_r", "media_g", "media_b",
    "desv_r", "desv_g", "desv_b",
    "brillo", "contraste", "exceso_verde",
]


def extract_hog(images: np.ndarray) -> np.ndarray:
    """
    Resume la orientación de los bordes en regiones de cada imagen mediante HOG.

    Args:
        images: Arreglo de imágenes RGB de tamaño 64 × 64.

    Returns:
        Matriz con un vector de características HOG por imagen.
    """
    return np.stack([
        hog(rgb2gray(image), orientations=9, pixels_per_cell=(16, 16),
            cells_per_block=(2, 2), block_norm="L2-Hys")
        for image in images
    ])


def image_features(arr: np.ndarray) -> dict:
    """Calcula las características de un arreglo uint8 (alto, ancho, 3)."""
    x = arr.astype(np.float64)
    medias = x.mean(axis=(0, 1))
    desvs = x.std(axis=(0, 1))
    gris = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
    return {
        "media_r": medias[0], "media_g": medias[1], "media_b": medias[2],
        "desv_r": desvs[0], "desv_g": desvs[1], "desv_b": desvs[2],
        "brillo": gris.mean(),
        "contraste": gris.std(),
        # Índice de verdor simple: 2G - R - B (sobre medias). Alto en vegetación.
        "exceso_verde": 2 * medias[1] - medias[0] - medias[2],
        "hash_pixeles": hashlib.md5(arr.tobytes()).hexdigest(),
        "legible": True,
    }


def extract_features(meta: pd.DataFrame, raiz: str | Path, verbose: bool = True) -> pd.DataFrame:
    """Recorre las imágenes de ``meta`` y devuelve ``meta`` + características."""
    raiz = Path(raiz)
    filas = []
    total = len(meta)
    for i, ruta in enumerate(meta["ruta"], start=1):
        try:
            filas.append(image_features(read_image(raiz / ruta)))
        except Exception:  # noqa: BLE001 - imagen dañada
            vacio = {f: np.nan for f in FEATURES}
            vacio.update(hash_pixeles="", legible=False)
            filas.append(vacio)
        if verbose and i % 5000 == 0:
            print(f"  características: {i}/{total}")
    return pd.concat([meta.reset_index(drop=True), pd.DataFrame(filas)], axis=1)


def read_features(ruta: str | Path) -> pd.DataFrame:
    """Lee una tabla de características guardada en CSV respetando los tipos de hash y legible."""
    df = pd.read_csv(ruta, dtype={"hash_pixeles": str}, keep_default_na=False, na_values=[""])
    df["hash_pixeles"] = df["hash_pixeles"].fillna("")
    df["legible"] = df["legible"].astype(bool)
    return df


def load_or_extract_features(meta: pd.DataFrame, raiz: str | Path, cache: str | Path,
                             force: bool = False) -> pd.DataFrame:
    """Devuelve las características desde ``cache`` (CSV) si existe; si no, las calcula y guarda."""
    cache = Path(cache)
    if cache.exists() and not force:
        return read_features(cache)
    df = extract_features(meta, raiz)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False, encoding="utf-8")
    return df
