"""División estratificada en entrenamiento / validación / prueba y estadísticas de normalización."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from eurosat_landuse.preprocessing.images import read_image

SEED = 42


def stratified_split(df: pd.DataFrame, val: float = 0.15, test: float = 0.15,
                     seed: int = SEED) -> pd.DataFrame:
    """Devuelve ``df`` con la columna ``particion`` (train/val/test), estratificada por clase."""
    idx = np.arange(len(df))
    y = df["clase"].to_numpy()
    idx_tr, idx_tmp = train_test_split(idx, test_size=val + test, stratify=y, random_state=seed)
    idx_val, idx_te = train_test_split(
        idx_tmp, test_size=test / (val + test), stratify=y[idx_tmp], random_state=seed
    )
    out = df.copy()
    out["particion"] = ""
    out.iloc[idx_tr, out.columns.get_loc("particion")] = "train"
    out.iloc[idx_val, out.columns.get_loc("particion")] = "val"
    out.iloc[idx_te, out.columns.get_loc("particion")] = "test"
    return out


def compute_channel_stats(df_train: pd.DataFrame, raiz) -> dict:
    """Media y desviación por canal (en escala [0, 1]) calculadas SOLO con entrenamiento."""
    from pathlib import Path

    raiz = Path(raiz)
    n = 0
    suma = np.zeros(3)
    suma2 = np.zeros(3)
    for ruta in df_train["ruta"]:
        x = read_image(raiz / ruta).astype(np.float64) / 255.0
        n += x.shape[0] * x.shape[1]
        suma += x.sum(axis=(0, 1))
        suma2 += (x ** 2).sum(axis=(0, 1))
    media = suma / n
    std = np.sqrt(suma2 / n - media ** 2)
    return {"mean": media.tolist(), "std": std.tolist(), "n_imagenes": int(len(df_train))}
