"""División estratificada en entrenamiento / validación / prueba y estadísticas de normalización."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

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


def compute_channel_stats(df_train: pd.DataFrame) -> dict:
    """Media y desviación por canal (en escala [0, 1]) calculadas SOLO con entrenamiento.

    Se obtienen de las características por imagen (``media_*`` y ``desv_*``) sin volver a leer
    los píxeles. Como tras la limpieza todas las imágenes tienen 64x64 píxeles, la media global
    es el promedio de las medias y la varianza global es
    promedio(desv² + media²) - media_global².
    """
    medias, desvs = [], []
    for c in "rgb":
        m = df_train[f"media_{c}"].to_numpy(dtype=np.float64)
        s = df_train[f"desv_{c}"].to_numpy(dtype=np.float64)
        media = m.mean()
        medias.append(float(media / 255.0))
        desvs.append(float(np.sqrt((s ** 2 + m ** 2).mean() - media ** 2) / 255.0))
    return {"mean": medias, "std": desvs, "n_imagenes": int(len(df_train))}
