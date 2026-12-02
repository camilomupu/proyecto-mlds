"""Análisis exploratorio: calidad de datos, estadísticas, relevancia de características, PCA."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif, mutual_info_classif

from eurosat_landuse.preprocessing.features import FEATURES
from eurosat_landuse.preprocessing.images import read_image


def quality_summary(feats: pd.DataFrame) -> dict:
    """Cuenta los problemas de calidad detectados en la tabla de características sin limpiar."""
    legibles = feats[feats["legible"]]
    n_ilegibles = int((~feats["legible"]).sum())
    tam_raro = int((~((legibles["ancho"] == 64) & (legibles["alto"] == 64) & (legibles["canales"] == 3))).sum())

    g = legibles.groupby("hash_pixeles")
    tam = g["clase"].transform("size")
    ncl = g["clase"].transform("nunique")
    dup_mismo = legibles[(tam > 1) & (ncl == 1)]
    dup_cruz = legibles[(tam > 1) & (ncl > 1)]

    q1, q3 = legibles["brillo"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    atipicas = legibles[(legibles["brillo"] < lo) | (legibles["brillo"] > hi)]
    uniformes = legibles[legibles["contraste"] < 2]

    return {
        "total": len(feats),
        "ilegibles": n_ilegibles,
        "tamano_distinto": tam_raro,
        "dup_misma_clase_imagenes": len(dup_mismo),
        "dup_misma_clase_grupos": int(dup_mismo["hash_pixeles"].nunique()),
        "dup_entre_clases_imagenes": len(dup_cruz),
        "dup_entre_clases_grupos": int(dup_cruz["hash_pixeles"].nunique()),
        "brillo_limites": (float(lo), float(hi)),
        "brillo_atipicas": len(atipicas),
        "brillo_atipicas_por_clase": atipicas["clase"].value_counts().to_dict(),
        "uniformes": len(uniformes),
        "uniformes_por_clase": uniformes["clase"].value_counts().to_dict(),
        "nulos_en_caracteristicas": int(legibles[FEATURES].isna().sum().sum()),
    }


def feature_stats_by_class(df: pd.DataFrame) -> pd.DataFrame:
    """Media de cada característica por clase."""
    return df.groupby("clase")[FEATURES].mean()


def rank_features(df: pd.DataFrame) -> pd.DataFrame:
    """Relevancia de cada característica para separar clases (ANOVA F e información mutua)."""
    X = df[FEATURES].to_numpy()
    y = df["clase"].to_numpy()
    f, p = f_classif(X, y)
    mi = mutual_info_classif(X, y, random_state=42)
    out = pd.DataFrame({"caracteristica": FEATURES, "F": f, "p_valor": p, "info_mutua": mi})
    return out.sort_values("F", ascending=False).reset_index(drop=True)


def feature_correlation(df: pd.DataFrame) -> pd.DataFrame:
    return df[FEATURES].corr()


def class_distances(df: pd.DataFrame) -> pd.DataFrame:
    """Distancia euclídea entre centroides de clase (características estandarizadas)."""
    z = (df[FEATURES] - df[FEATURES].mean()) / df[FEATURES].std(ddof=0)
    cent = z.groupby(df["clase"]).mean()
    d = np.linalg.norm(cent.to_numpy()[:, None, :] - cent.to_numpy()[None, :, :], axis=2)
    return pd.DataFrame(d, index=cent.index, columns=cent.index)


def closest_pairs(dist: pd.DataFrame, k: int = 3) -> list[tuple[str, str, float]]:
    pares = []
    nombres = list(dist.index)
    for i in range(len(nombres)):
        for j in range(i + 1, len(nombres)):
            pares.append((nombres[i], nombres[j], float(dist.iloc[i, j])))
    return sorted(pares, key=lambda t: t[2])[:k]


def mean_images(df: pd.DataFrame, raiz: str | Path, n_max: int = 300, seed: int = 42) -> dict:
    """Imagen promedio por clase (a partir de una muestra de hasta ``n_max`` imágenes por clase)."""
    raiz = Path(raiz)
    rng = np.random.default_rng(seed)
    out = {}
    for clase, sub in df.groupby("clase"):
        rutas = sub["ruta"].to_numpy()
        elegidas = rng.choice(rutas, size=min(n_max, len(rutas)), replace=False)
        out[clase] = np.mean([read_image(raiz / r) for r in elegidas], axis=0).astype(np.uint8)
    return out


def sample_images(df: pd.DataFrame, raiz: str | Path, n: int = 6, seed: int = 42) -> dict:
    raiz = Path(raiz)
    rng = np.random.default_rng(seed)
    out = {}
    for clase, sub in df.groupby("clase"):
        elegidas = rng.choice(sub["ruta"].to_numpy(), size=min(n, len(sub)), replace=False)
        out[clase] = [read_image(raiz / r) for r in elegidas]
    return out


def pixel_histograms(df: pd.DataFrame, raiz: str | Path, n_por_clase: int = 100, seed: int = 42) -> dict:
    """Histograma de intensidades (0-255, 32 bins) por canal, sobre una muestra de imágenes."""
    raiz = Path(raiz)
    rng = np.random.default_rng(seed)
    cuentas = np.zeros((3, 32))
    for _, sub in df.groupby("clase"):
        for r in rng.choice(sub["ruta"].to_numpy(), size=min(n_por_clase, len(sub)), replace=False):
            a = read_image(raiz / r)
            for c in range(3):
                cuentas[c] += np.histogram(a[..., c], bins=32, range=(0, 256))[0]
    return {"bins": np.linspace(0, 256, 33), "cuentas": cuentas / cuentas.sum(axis=1, keepdims=True)}


def pca_thumbnails(df: pd.DataFrame, raiz: str | Path, n_por_clase: int = 200, lado: int = 16,
                   seed: int = 42) -> dict:
    """PCA (2 componentes) sobre miniaturas lado x lado x 3 de una muestra por clase."""
    raiz = Path(raiz)
    rng = np.random.default_rng(seed)
    X, y = [], []
    for clase, sub in df.groupby("clase"):
        for r in rng.choice(sub["ruta"].to_numpy(), size=min(n_por_clase, len(sub)), replace=False):
            with Image.open(raiz / r) as img:
                mini = img.convert("RGB").resize((lado, lado), Image.BILINEAR)
            X.append(np.asarray(mini, dtype=np.float32).ravel() / 255.0)
            y.append(clase)
    X = np.array(X)
    pca = PCA(n_components=2, random_state=seed)
    Z = pca.fit_transform(X)
    return {"Z": Z, "y": np.array(y), "var": pca.explained_variance_ratio_.tolist()}
