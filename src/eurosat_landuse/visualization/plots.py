"""Figuras del análisis exploratorio (matplotlib, sin interfaz gráfica)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eurosat_landuse.preprocessing.features import FEATURES

plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight", "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9})


def _save(fig, ruta: Path) -> str:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta)
    plt.close(fig)
    return ruta.name


def class_distribution(df: pd.DataFrame, ruta: Path) -> str:
    # Orden estable en empates: de abajo hacia arriba, así que el alfabético queda arriba.
    cuentas = df["clase"].value_counts().sort_index(ascending=False).sort_values(kind="stable")
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.barh(cuentas.index, cuentas.values, color="#3b6ea5")
    for i, v in enumerate(cuentas.values):
        ax.text(v, i, f" {v}", va="center")
    ax.set_xlabel("Número de imágenes")
    ax.set_title("Distribución de clases")
    return _save(fig, ruta)


def samples_per_class(muestras: dict, ruta: Path) -> str:
    clases = list(muestras)
    n = max(len(v) for v in muestras.values())
    fig, axes = plt.subplots(len(clases), n, figsize=(1.2 * n, 1.2 * len(clases)))
    for i, c in enumerate(clases):
        for j in range(n):
            ax = axes[i, j]
            ax.axis("off")
            if j < len(muestras[c]):
                ax.imshow(muestras[c][j])
            if j == 0:
                ax.text(-0.1, 0.5, c, transform=ax.transAxes, ha="right", va="center", fontsize=8)
    fig.suptitle("Muestras aleatorias por clase", y=0.995)
    return _save(fig, ruta)


def mean_image_per_class(medias: dict, ruta: Path) -> str:
    clases = list(medias)
    fig, axes = plt.subplots(2, 5, figsize=(9, 4))
    for ax, c in zip(axes.ravel(), clases):
        ax.imshow(medias[c])
        ax.set_title(c, fontsize=8)
        ax.axis("off")
    fig.suptitle("Imagen promedio por clase")
    return _save(fig, ruta)


def mean_color_per_class(df: pd.DataFrame, ruta: Path) -> str:
    m = df.groupby("clase")[["media_r", "media_g", "media_b"]].mean()
    x = np.arange(len(m))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for k, (col, color) in enumerate(zip(m.columns, ["#c0392b", "#27ae60", "#2980b9"])):
        ax.bar(x + (k - 1) * 0.27, m[col], width=0.27, color=color, label=col[-1].upper())
    ax.set_xticks(x)
    ax.set_xticklabels(m.index, rotation=40, ha="right")
    ax.set_ylabel("Intensidad media (0-255)")
    ax.set_title("Color medio por clase")
    ax.legend(title="Canal", frameon=False)
    return _save(fig, ruta)


def brightness_boxplot(df: pd.DataFrame, ruta: Path) -> str:
    orden = df.groupby("clase")["brillo"].median().sort_values().index
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.boxplot([df.loc[df["clase"] == c, "brillo"] for c in orden], showfliers=True,
               flierprops={"markersize": 2, "alpha": 0.4})
    ax.set_xticks(range(1, len(orden) + 1))
    ax.set_xticklabels(orden, rotation=40, ha="right")
    ax.set_ylabel("Brillo (luminancia media)")
    ax.set_title("Brillo por clase")
    return _save(fig, ruta)


def pixel_histograms(h: dict, ruta: Path) -> str:
    centros = (h["bins"][:-1] + h["bins"][1:]) / 2
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for c, color, n in zip(range(3), ["#c0392b", "#27ae60", "#2980b9"], "RGB"):
        ax.plot(centros, h["cuentas"][c], color=color, label=n)
    ax.set_xlabel("Intensidad del píxel")
    ax.set_ylabel("Proporción de píxeles")
    ax.set_title("Histograma de intensidades por canal (muestra)")
    ax.legend(frameon=False)
    return _save(fig, ruta)


def feature_ranking(rank: pd.DataFrame, ruta: Path) -> str:
    r = rank.sort_values("F")
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.barh(r["caracteristica"], r["F"], color="#3b6ea5")
    ax.set_xlabel("Estadístico F (ANOVA)")
    ax.set_title("Capacidad de cada característica para separar clases")
    return _save(fig, ruta)


def feature_correlation(corr: pd.DataFrame, ruta: Path) -> str:
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(FEATURES)))
    ax.set_yticks(range(len(FEATURES)))
    ax.set_xticklabels(FEATURES, rotation=45, ha="right")
    ax.set_yticklabels(FEATURES)
    for i in range(len(FEATURES)):
        for j in range(len(FEATURES)):
            ax.text(j, i, f"{corr.iloc[i, j]:.1f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Correlación entre características")
    return _save(fig, ruta)


def class_similarity(dist: pd.DataFrame, ruta: Path) -> str:
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(dist.to_numpy(), cmap="viridis_r")
    ax.set_xticks(range(len(dist)))
    ax.set_yticks(range(len(dist)))
    ax.set_xticklabels(dist.columns, rotation=45, ha="right")
    ax.set_yticklabels(dist.index)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Distancia entre centroides")
    ax.set_title("Similitud entre clases (menor = más parecidas)")
    return _save(fig, ruta)


def pca_scatter(p: dict, ruta: Path) -> str:
    fig, ax = plt.subplots(figsize=(6.4, 5))
    cmap = plt.get_cmap("tab10")
    for k, c in enumerate(sorted(set(p["y"]))):
        m = p["y"] == c
        ax.scatter(p["Z"][m, 0], p["Z"][m, 1], s=6, alpha=0.6, color=cmap(k), label=c)
    ax.set_xlabel(f"PC1 ({p['var'][0]:.0%} de la varianza)")
    ax.set_ylabel(f"PC2 ({p['var'][1]:.0%} de la varianza)")
    ax.set_title("PCA de miniaturas 16x16 (muestra)")
    ax.legend(markerscale=2, fontsize=7, frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left")
    return _save(fig, ruta)
