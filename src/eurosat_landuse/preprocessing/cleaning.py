"""Reglas de limpieza del conjunto de datos y registro de las acciones realizadas."""

from __future__ import annotations

import pandas as pd


def flag_problems(feats: pd.DataFrame) -> pd.DataFrame:
    """Marca los problemas de cada imagen (mismo índice que ``feats``).

    Columnas devueltas (booleanas):
      - ``valida``: se pudo leer y es de 64x64x3.
      - ``dup_entre_clases``: sus píxeles son idénticos a los de una imagen de otra clase.
      - ``dup_misma_clase``: pertenece a un grupo de duplicados exactos de una sola clase.
      - ``copia_extra``: duplicado de la misma clase que no es la primera copia del grupo.

    Es la única definición de estos problemas: la usan la limpieza y el análisis exploratorio.
    """
    valida = (
        feats["legible"].astype(bool)
        & (feats["ancho"] == 64) & (feats["alto"] == 64) & (feats["canales"] == 3)
    )
    grupos = feats[valida].groupby("hash_pixeles")["clase"]
    tam = grupos.transform("size")
    n_clases = grupos.transform("nunique")

    flags = pd.DataFrame({"valida": valida}, index=feats.index)
    flags["dup_entre_clases"] = ((tam > 1) & (n_clases > 1)).reindex(feats.index, fill_value=False)
    flags["dup_misma_clase"] = ((tam > 1) & (n_clases == 1)).reindex(feats.index, fill_value=False)
    flags["copia_extra"] = flags["dup_misma_clase"] & feats.duplicated("hash_pixeles", keep="first")
    return flags


def clean_dataset(feats: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Aplica la política de limpieza y devuelve (tabla limpia, conteos de acciones).

    Política:
      1. Valores faltantes: las imágenes ilegibles (sin características) o que no son 64x64x3
         se eliminan; no se imputan, porque no hay forma fiable de reconstruir los píxeles.
      2. Duplicados exactos (mismos píxeles) con etiquetas distintas: se eliminan todas las copias
         (la etiqueta es ambigua).
      3. Duplicados exactos con la misma etiqueta: se conserva la primera copia.
    Las imágenes casi uniformes (contraste < 2) NO se eliminan: se reportan, porque pueden ser
    ejemplos válidos (p. ej. un lago o mar muy homogéneo).
    """
    f = flag_problems(feats)
    quitar = ~f["valida"] | f["dup_entre_clases"] | f["copia_extra"]
    limpio = feats[~quitar].reset_index(drop=True)
    acciones = {
        "imagenes_iniciales": len(feats),
        "eliminadas_ilegibles_o_tamano": int((~f["valida"]).sum()),
        "eliminadas_duplicados_entre_clases": int(f["dup_entre_clases"].sum()),
        "eliminadas_duplicados_misma_clase": int(f["copia_extra"].sum()),
        "imagenes_finales": len(limpio),
    }
    return limpio, acciones
