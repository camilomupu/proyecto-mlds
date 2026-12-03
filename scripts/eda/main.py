"""Análisis exploratorio de EuroSAT: figuras y reporte docs/data/data_summary.md.

No repite el preprocesamiento: lee las salidas de ``scripts/preprocessing/main.py``
(data/processed/), así que ese script debe ejecutarse antes.

    python scripts/preprocessing/main.py
    python scripts/eda/main.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from eurosat_landuse.database import find_dataset_root
from eurosat_landuse.eda import analysis as an
from eurosat_landuse.eda.report import render_summary
from eurosat_landuse.preprocessing import read_features
from eurosat_landuse.visualization import plots as pl

RAIZ_REPO = Path(__file__).resolve().parents[2]
ENTRADAS = ("eurosat_features.csv", "eurosat_clean_split.csv", "cleaning_actions.json",
            "normalization_stats.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=RAIZ_REPO / "data" / "raw")
    ap.add_argument("--processed-dir", type=Path, default=RAIZ_REPO / "data" / "processed")
    ap.add_argument("--docs-dir", type=Path, default=RAIZ_REPO / "docs" / "data")
    args = ap.parse_args()
    pdir = args.processed_dir

    faltan = [f for f in ENTRADAS if not (pdir / f).exists()]
    raiz = find_dataset_root(args.data_dir)
    if faltan or raiz is None:
        sys.exit(f"Faltan datos ({', '.join(faltan) or args.data_dir}). "
                 "Ejecute primero scripts/data_acquisition/main.py y scripts/preprocessing/main.py.")

    feats = read_features(pdir / "eurosat_features.csv")          # sin limpiar
    split = read_features(pdir / "eurosat_clean_split.csv")       # limpio + columna particion
    acciones = json.loads((pdir / "cleaning_actions.json").read_text(encoding="utf-8"))
    stats = json.loads((pdir / "normalization_stats.json").read_text(encoding="utf-8"))

    q = an.quality_summary(feats)
    por_clase = an.feature_stats_by_class(split)
    rank = an.rank_features(split)
    corr = an.feature_correlation(split)
    dist = an.class_distances(split)
    pares = an.closest_pairs(dist, 3)
    pca = an.pca_thumbnails(split, raiz)

    fdir = args.docs_dir / "figures"
    figuras = {
        "class_distribution": pl.class_distribution(feats, fdir / "class_distribution.png"),
        "samples_per_class": pl.samples_per_class(an.sample_images(split, raiz), fdir / "samples_per_class.png"),
        "mean_image_per_class": pl.mean_image_per_class(an.mean_images(split, raiz), fdir / "mean_image_per_class.png"),
        "mean_color_per_class": pl.mean_color_per_class(split, fdir / "mean_color_per_class.png"),
        "brightness_boxplot": pl.brightness_boxplot(split, fdir / "brightness_boxplot.png"),
        "pixel_histograms": pl.pixel_histograms(an.pixel_histograms(split, raiz), fdir / "pixel_histograms.png"),
        "feature_ranking": pl.feature_ranking(rank, fdir / "feature_ranking.png"),
        "feature_correlation": pl.feature_correlation(corr, fdir / "feature_correlation.png"),
        "class_similarity": pl.class_similarity(dist, fdir / "class_similarity.png"),
        "pca_scatter": pl.pca_scatter(pca, fdir / "pca_scatter.png"),
    }

    texto = render_summary(
        feats=feats, limpio=split, q=q, acciones=acciones, por_clase=por_clase, rank=rank,
        corr=corr, dist=dist, pares=pares, pca_var=pca["var"], split=split, stats=stats,
        figuras=figuras,
    )
    salida = args.docs_dir / "data_summary.md"
    salida.write_text(texto, encoding="utf-8")
    print(f"Reporte escrito en {salida}")
    print(f"Figuras en {fdir}")


if __name__ == "__main__":
    main()
