"""Análisis exploratorio de EuroSAT: figuras y reporte docs/data/data_summary.md.

Requiere haber ejecutado antes ``scripts/data_acquisition/main.py`` (o pasar --data-dir).

    python scripts/eda/main.py
    python scripts/eda/main.py --force      # recalcular características aunque exista la caché
"""

from __future__ import annotations

import argparse
from pathlib import Path

from eurosat_landuse.database import load_eurosat
from eurosat_landuse.eda import analysis as an
from eurosat_landuse.eda.report import render_summary
from eurosat_landuse.preprocessing import (
    clean_dataset,
    compute_channel_stats,
    load_or_extract_features,
    stratified_split,
)
from eurosat_landuse.visualization import plots as pl

RAIZ_REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=RAIZ_REPO / "data" / "raw")
    ap.add_argument("--processed-dir", type=Path, default=RAIZ_REPO / "data" / "processed")
    ap.add_argument("--docs-dir", type=Path, default=RAIZ_REPO / "docs" / "data")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    meta, raiz = load_eurosat(args.data_dir, download=not args.no_download)
    feats = load_or_extract_features(meta, raiz, args.processed_dir / "eurosat_features.csv", args.force)

    q = an.quality_summary(feats)
    limpio, acciones = clean_dataset(feats)
    split = stratified_split(limpio)
    stats = compute_channel_stats(split[split["particion"] == "train"], raiz)

    por_clase = an.feature_stats_by_class(limpio)
    rank = an.rank_features(limpio)
    corr = an.feature_correlation(limpio)
    dist = an.class_distances(limpio)
    pares = an.closest_pairs(dist, 3)
    pca = an.pca_thumbnails(limpio, raiz)

    fdir = args.docs_dir / "figures"
    figuras = {
        "class_distribution": pl.class_distribution(feats, fdir / "class_distribution.png"),
        "samples_per_class": pl.samples_per_class(an.sample_images(limpio, raiz), fdir / "samples_per_class.png"),
        "mean_image_per_class": pl.mean_image_per_class(an.mean_images(limpio, raiz), fdir / "mean_image_per_class.png"),
        "mean_color_per_class": pl.mean_color_per_class(limpio, fdir / "mean_color_per_class.png"),
        "brightness_boxplot": pl.brightness_boxplot(limpio, fdir / "brightness_boxplot.png"),
        "pixel_histograms": pl.pixel_histograms(an.pixel_histograms(limpio, raiz), fdir / "pixel_histograms.png"),
        "feature_ranking": pl.feature_ranking(rank, fdir / "feature_ranking.png"),
        "feature_correlation": pl.feature_correlation(corr, fdir / "feature_correlation.png"),
        "class_similarity": pl.class_similarity(dist, fdir / "class_similarity.png"),
        "pca_scatter": pl.pca_scatter(pca, fdir / "pca_scatter.png"),
    }

    texto = render_summary(
        feats=feats, limpio=limpio, q=q, acciones=acciones, por_clase=por_clase, rank=rank,
        corr=corr, dist=dist, pares=pares, pca_var=pca["var"], split=split, stats=stats,
        figuras=figuras,
    )
    salida = args.docs_dir / "data_summary.md"
    salida.write_text(texto, encoding="utf-8")
    print(f"Reporte escrito en {salida}")
    print(f"Figuras en {fdir}")
    print("Acciones de limpieza:", acciones)


if __name__ == "__main__":
    main()
