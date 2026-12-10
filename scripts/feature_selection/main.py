"""Compara técnicas de selección y extracción de características con la regresión logística.

Usa la partición de la fase 2 (solo entrenamiento para ajustar y validación para comparar):

1. Conjuntos completos: color (9 variables), HOG y color + HOG.
2. Selección por filtro: SelectKBest con ANOVA F sobre color + HOG, para varios k.
3. Extracción por PCA sobre color + HOG, para varias fracciones de varianza conservada.

    python scripts/feature_selection/main.py

Escribe resultados.json en data/processed/seleccion_caracteristicas/ y la figura
docs/modeling/figures/seleccion_caracteristicas.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from eurosat_landuse.database import find_dataset_root
from eurosat_landuse.preprocessing.features import FEATURES, extract_hog
from eurosat_landuse.preprocessing.images import read_image
from eurosat_landuse.preprocessing.selection import (
    anova_curve,
    anova_ranking,
    compare_feature_sets,
    pca_curve,
)
from eurosat_landuse.visualization.modeling import save_feature_selection

RAIZ_REPO = Path(__file__).resolve().parents[2]
KS = (10, 25, 50, 100, 150, 200, 250)
VARIANZAS = (0.80, 0.90, 0.95, 0.99)


def hog_matrix(root: Path, paths: list[str]) -> np.ndarray:
    """Calcula HOG leyendo las imágenes por lotes para no tenerlas todas en memoria."""
    blocks = []
    for start in range(0, len(paths), 2000):
        images = np.stack([read_image(root / p) for p in paths[start:start + 2000]])
        blocks.append(extract_hog(images))
    return np.vstack(blocks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=RAIZ_REPO / "data/raw")
    parser.add_argument("--processed-dir", type=Path, default=RAIZ_REPO / "data/processed")
    parser.add_argument("--figure", type=Path,
                        default=RAIZ_REPO / "docs/modeling/figures/seleccion_caracteristicas.png")
    args = parser.parse_args()

    root = find_dataset_root(args.data_dir)
    split_csv = args.processed_dir / "eurosat_clean_split.csv"
    mapping_json = args.processed_dir / "class_mapping.json"
    if root is None or not split_csv.is_file() or not mapping_json.is_file():
        parser.error("Faltan datos. Ejecuta primero scripts/preprocessing/main.py.")

    split = pd.read_csv(split_csv)
    mapping = json.loads(mapping_json.read_text(encoding="utf-8"))
    classes = sorted(mapping, key=mapping.get)
    train = split[split["particion"] == "train"]
    val = split[split["particion"] == "val"]
    y_train = train["clase"].map(mapping).to_numpy()
    y_val = val["clase"].map(mapping).to_numpy()

    print("Extrayendo HOG…", flush=True)
    hog_train = hog_matrix(root, train["ruta"].tolist())
    hog_val = hog_matrix(root, val["ruta"].tolist())
    color_train, color_val = train[FEATURES].to_numpy(), val[FEATURES].to_numpy()
    both_train = np.column_stack((color_train, hog_train))
    both_val = np.column_stack((color_val, hog_val))
    names = FEATURES + [f"hog_{i:03d}" for i in range(hog_train.shape[1])]

    print("Comparando conjuntos completos…", flush=True)
    sets = compare_feature_sets(
        {"Color": (color_train, color_val), "HOG": (hog_train, hog_val),
         "Color + HOG": (both_train, both_val)},
        y_train, y_val, classes,
    )
    print("Selección por ANOVA F…", flush=True)
    ks = [k for k in KS if k < both_train.shape[1]]
    anova = anova_curve(both_train, y_train, both_val, y_val, classes, ks)
    print("Extracción por PCA…", flush=True)
    pca = pca_curve(both_train, y_train, both_val, y_val, classes, list(VARIANZAS))

    ranking = anova_ranking(both_train, y_train, names)
    best_anova = max(anova, key=lambda r: r["f1_macro"])
    top = [r["variable"] for r in ranking[:best_anova["k"]]]
    results = {
        "n_train": len(train),
        "n_val": len(val),
        "conjunto_base": "Color + HOG",
        "conjuntos": sets,
        "anova": anova,
        "pca": pca,
        "mejor_anova": {**best_anova, "variables_color": sum(v in FEATURES for v in top),
                        "variables_hog": sum(v.startswith("hog_") for v in top)},
        "mejor_pca": max(pca, key=lambda r: r["f1_macro"]),
        "ranking_anova_top20": ranking[:20],
    }

    out = args.processed_dir / "seleccion_caracteristicas"
    out.mkdir(parents=True, exist_ok=True)
    (out / "resultados.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n",
                                         encoding="utf-8")
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    save_feature_selection(results, args.figure)

    for row in sets:
        print(f"{row['conjunto']:<12} {row['n_variables']:>4} var. | F1 {row['f1_macro']:.4f} | "
              f"exactitud {row['exactitud']:.4f}")
    for row in anova:
        print(f"ANOVA k={row['k']:<4} F1 {row['f1_macro']:.4f}")
    for row in pca:
        print(f"PCA {row['varianza']:.0%} ({row['n_componentes']} comp.) F1 {row['f1_macro']:.4f}")
    print(f"Resultados en {out} | figura en {args.figure}")


if __name__ == "__main__":
    main()
