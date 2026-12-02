"""Carga del conjunto de datos EuroSAT (versión RGB).

EuroSAT (Helber et al., 2019) contiene 27 000 parches de 64x64 píxeles de imágenes
Sentinel-2 sobre Europa, organizados en 10 clases de uso del suelo. Se distribuye
como un .zip con una carpeta por clase y una imagen JPEG por parche.

Este módulo descarga y descomprime el .zip (si hace falta), localiza las carpetas de
clase y construye una tabla de metadatos con una fila por imagen. Las imágenes en sí
no se cargan en memoria: la tabla guarda su ruta para leerlas en las fases siguientes.
"""

from __future__ import annotations

import os
import shutil
import urllib.request
import warnings
import zipfile
from pathlib import Path

import pandas as pd
from PIL import Image

CLASSES = (
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
)

# Número de imágenes por clase en el conjunto original (suman 27 000).
EXPECTED_COUNTS = {
    "AnnualCrop": 3000,
    "Forest": 3000,
    "HerbaceousVegetation": 3000,
    "Highway": 2500,
    "Industrial": 2500,
    "Pasture": 2000,
    "PermanentCrop": 2500,
    "Residential": 3000,
    "River": 2500,
    "SeaLake": 3000,
}

# Fuentes en orden de preferencia: Zenodo (oficial) y el alojamiento anterior del DFKI.
URLS = (
    "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1",
    "https://madm.dfki.de/files/sentinel/EuroSAT.zip",
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
COLUMNS = ["ruta", "clase", "ancho", "alto", "canales"]


def find_dataset_root(base: str | Path) -> Path | None:
    """Devuelve la carpeta que contiene una subcarpeta por cada clase, o ``None``.

    El nombre de la carpeta raíz cambia según la fuente (``EuroSAT_RGB``, ``2750``...),
    así que se busca por su contenido y no por su nombre.
    """
    base = Path(base)
    if not base.is_dir():
        return None
    esperadas = set(CLASSES)
    for dirpath, dirnames, _ in os.walk(base):
        if esperadas <= set(dirnames):
            return Path(dirpath)
    return None


def download_eurosat(
    data_dir: str | Path = "data/raw",
    urls: tuple[str, ...] = URLS,
    timeout: int = 60,
) -> Path:
    """Descarga y descomprime EuroSAT en ``data_dir``; devuelve la carpeta de las clases."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "eurosat_rgb.zip"
    errores: list[str] = []

    for url in urls:
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp, open(zip_path, "wb") as out:
                shutil.copyfileobj(resp, out)
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(data_dir)
            raiz = find_dataset_root(data_dir)
            if raiz is None:
                raise RuntimeError("el .zip no tiene la estructura esperada (una carpeta por clase)")
            return raiz
        except Exception as exc:  # noqa: BLE001 - se prueba la siguiente fuente
            errores.append(f"  - {url}: {type(exc).__name__}: {exc}")
        finally:
            zip_path.unlink(missing_ok=True)

    raise RuntimeError(
        "No fue posible descargar EuroSAT desde ninguna fuente:\n"
        + "\n".join(errores)
        + "\nDescargue la versión RGB manualmente desde https://zenodo.org/records/7711810, "
        f"descomprímala dentro de '{data_dir}' y vuelva a ejecutar."
    )


def build_metadata(raiz: str | Path) -> pd.DataFrame:
    """Construye la tabla de metadatos (una fila por imagen) a partir de las carpetas de clase.

    Si una imagen no se puede abrir, se registra con ancho, alto y canales en 0 para que el
    análisis exploratorio la reporte (no se detiene la carga).
    """
    raiz = Path(raiz)
    filas = []
    for clase in CLASSES:
        for archivo in sorted((raiz / clase).iterdir()):
            if archivo.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                with Image.open(archivo) as img:  # solo lee el encabezado, no los píxeles
                    ancho, alto = img.size
                    canales = len(img.getbands())
            except Exception:  # noqa: BLE001 - archivo dañado
                ancho = alto = canales = 0
            filas.append((archivo.relative_to(raiz).as_posix(), clase, ancho, alto, canales))
    return pd.DataFrame(filas, columns=COLUMNS)


def _check(df: pd.DataFrame) -> None:
    """Comprueba el número de imágenes por clase; las anomalías de tamaño solo se advierten."""
    if df.empty:
        raise ValueError("No se encontró ninguna imagen.")
    cuentas = df["clase"].value_counts().to_dict()
    distintos = {c: (cuentas.get(c, 0), n) for c, n in EXPECTED_COUNTS.items() if cuentas.get(c, 0) != n}
    if distintos:
        detalle = ", ".join(f"{c}: {a} (esperadas {n})" for c, (a, n) in distintos.items())
        raise ValueError(f"El número de imágenes por clase no coincide con el original: {detalle}")
    ilegibles = int((df["ancho"] == 0).sum())
    if ilegibles:
        warnings.warn(f"{ilegibles} imagen(es) no se pudieron abrir; se reportarán en el análisis exploratorio.")
    legibles = df[df["ancho"] > 0]
    raras = int((~((legibles["ancho"] == 64) & (legibles["alto"] == 64) & (legibles["canales"] == 3))).sum())
    if raras:
        warnings.warn(f"{raras} imagen(es) no son de 64x64 píxeles con 3 canales (RGB).")


def load_eurosat(
    data_dir: str | Path = "data/raw",
    download: bool = True,
    validate: bool = True,
) -> tuple[pd.DataFrame, Path]:
    """Carga EuroSAT y devuelve ``(metadatos, carpeta_raiz)``.

    Si ``data_dir`` ya contiene el conjunto, lo usa; si no y ``download=True``, lo descarga.
    La tabla tiene las columnas ``ruta`` (relativa a la raíz), ``clase``, ``ancho``,
    ``alto`` y ``canales``.
    """
    raiz = find_dataset_root(data_dir)
    if raiz is None:
        if not download:
            raise FileNotFoundError(
                f"No se encontró EuroSAT en '{data_dir}'. Use download=True o descárguelo a mano."
            )
        raiz = download_eurosat(data_dir)
    df = build_metadata(raiz)
    if validate:
        _check(df)
    return df, raiz
