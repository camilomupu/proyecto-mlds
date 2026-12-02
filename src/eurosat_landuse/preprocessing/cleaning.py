"""Reglas de limpieza del conjunto de datos y registro de las acciones realizadas."""

from __future__ import annotations

import pandas as pd


def clean_dataset(feats: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Aplica la política de limpieza y devuelve (tabla limpia, conteos de acciones).

    Política:
      1. Se eliminan las imágenes ilegibles o que no son 64x64x3.
      2. Duplicados exactos (mismos píxeles) con etiquetas distintas: se eliminan todas las copias
         (la etiqueta es ambigua).
      3. Duplicados exactos con la misma etiqueta: se conserva la primera copia.
    Las imágenes casi uniformes (contraste < 2) NO se eliminan: se reportan, porque pueden ser
    ejemplos válidos (p. ej. un lago o mar muy homogéneo).
    """
    n0 = len(feats)
    df = feats[feats["legible"]].copy()
    df = df[(df["ancho"] == 64) & (df["alto"] == 64) & (df["canales"] == 3)]
    n_ilegibles = n0 - len(df)

    clases_por_hash = df.groupby("hash_pixeles")["clase"].nunique()
    conflicto = set(clases_por_hash[clases_por_hash > 1].index)
    mask_conf = df["hash_pixeles"].isin(conflicto)
    n_conflicto = int(mask_conf.sum())
    df = df[~mask_conf]

    dup = df.duplicated(subset="hash_pixeles", keep="first")
    n_dup = int(dup.sum())
    df = df[~dup]

    acciones = {
        "imagenes_iniciales": n0,
        "eliminadas_ilegibles_o_tamano": n_ilegibles,
        "eliminadas_duplicados_entre_clases": n_conflicto,
        "eliminadas_duplicados_misma_clase": n_dup,
        "imagenes_finales": len(df),
    }
    return df.reset_index(drop=True), acciones
