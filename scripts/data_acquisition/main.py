"""Adquisición de datos: descarga EuroSAT (RGB) y guarda la tabla de metadatos.

Uso (desde la raíz del repositorio, con ``pip install -e .`` ya ejecutado)::

    python scripts/data_acquisition/main.py
    python scripts/data_acquisition/main.py --data-dir data/raw --no-download
"""

from __future__ import annotations

import argparse
from pathlib import Path

from eurosat_landuse.database import load_eurosat

RAIZ_REPO = Path(__file__).resolve().parents[2]
DATOS_POR_DEFECTO = RAIZ_REPO / "data" / "raw"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DATOS_POR_DEFECTO)
    parser.add_argument(
        "--no-download", action="store_true", help="No descargar: usar solo lo que ya hay en --data-dir"
    )
    args = parser.parse_args()

    df, raiz = load_eurosat(args.data_dir, download=not args.no_download)

    salida = args.data_dir / "eurosat_metadata.csv"
    df.to_csv(salida, index=False, encoding="utf-8")

    print(f"Imágenes: {len(df)} | Clases: {df['clase'].nunique()}")
    print(f"Tamaño de imagen (ancho x alto x canales): "
          f"{df['ancho'].iloc[0]} x {df['alto'].iloc[0]} x {df['canales'].iloc[0]}")
    print("Imágenes por clase:")
    print(df["clase"].value_counts().sort_index().to_string())
    print(f"Imágenes en: {raiz}")
    print(f"Metadatos en: {salida}")


if __name__ == "__main__":
    main()
