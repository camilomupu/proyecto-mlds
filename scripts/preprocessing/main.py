"""Preprocesamiento: limpieza, partición estratificada y estadísticas de normalización.

Escribe en data/processed/: eurosat_clean_split.csv, normalization_stats.json, class_mapping.json.

    python scripts/preprocessing/main.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eurosat_landuse.database import CLASSES, load_eurosat
from eurosat_landuse.preprocessing import (
    clean_dataset,
    compute_channel_stats,
    load_or_extract_features,
    stratified_split,
)

RAIZ_REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=RAIZ_REPO / "data" / "raw")
    ap.add_argument("--processed-dir", type=Path, default=RAIZ_REPO / "data" / "processed")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    meta, raiz = load_eurosat(args.data_dir, download=not args.no_download)
    feats = load_or_extract_features(meta, raiz, args.processed_dir / "eurosat_features.csv", args.force)
    limpio, acciones = clean_dataset(feats)
    split = stratified_split(limpio)
    stats = compute_channel_stats(split[split["particion"] == "train"], raiz)

    args.processed_dir.mkdir(parents=True, exist_ok=True)
    split.to_csv(args.processed_dir / "eurosat_clean_split.csv", index=False, encoding="utf-8")
    (args.processed_dir / "normalization_stats.json").write_text(json.dumps(stats, indent=2))
    (args.processed_dir / "class_mapping.json").write_text(
        json.dumps({c: i for i, c in enumerate(CLASSES)}, indent=2)
    )

    print("Acciones de limpieza:", acciones)
    print(split["particion"].value_counts().to_string())
    print("Media/desv. por canal (train):", stats["mean"], stats["std"])
    print(f"Archivos en {args.processed_dir}")


if __name__ == "__main__":
    main()
