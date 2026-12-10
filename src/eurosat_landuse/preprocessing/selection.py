"""Selección y extracción de características para la regresión logística.

Se comparan tres técnicas sobre las características manuales (color y HOG):

- **Conjuntos de características**: color solo, HOG solo y ambos, para medir qué aporta cada grupo.
- **Selección por filtro (ANOVA F)**: ``SelectKBest`` conserva las k variables con mayor F; el EDA
  mostró que las de color son muy redundantes entre sí (r = 0,99), así que no todas aportan.
- **Extracción por PCA**: proyecta las variables estandarizadas en componentes no correlacionadas
  que conservan una fracción de la varianza.

Todos los selectores se ajustan dentro de un ``Pipeline`` solo con entrenamiento, para que
validación no influya en qué variables se eligen.
"""

from __future__ import annotations

import time

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from eurosat_landuse.evaluation.metrics import classification_metrics
from eurosat_landuse.preprocessing.splits import SEED


def logistic_pipeline(selector=None) -> Pipeline:
    """Estandariza, aplica el selector opcional y ajusta una regresión logística multinomial."""
    steps = [("escalado", StandardScaler())]
    if selector is not None:
        steps.append(("seleccion", selector))
    steps.append(("modelo", LogisticRegression(max_iter=1000, random_state=SEED)))
    return Pipeline(steps)


def fit_and_score(pipeline: Pipeline, x_train, y_train, x_val, y_val, classes: list[str]) -> dict:
    """Ajusta el pipeline con entrenamiento y lo evalúa en validación."""
    start = time.perf_counter()
    pipeline.fit(x_train, y_train)
    seconds = time.perf_counter() - start
    metrics = classification_metrics(y_val, pipeline.predict(x_val), classes)
    return {
        "exactitud": metrics["exactitud"],
        "f1_macro": metrics["f1_macro"],
        "recall_minimo": min(metrics["recall_por_clase"].values()),
        "segundos_ajuste": round(seconds, 2),
    }


def compare_feature_sets(sets: dict, y_train, y_val, classes: list[str]) -> list[dict]:
    """Evalúa cada conjunto ``{nombre: (x_train, x_val)}`` con todas sus variables."""
    rows = []
    for name, (x_train, x_val) in sets.items():
        scores = fit_and_score(logistic_pipeline(), x_train, y_train, x_val, y_val, classes)
        rows.append({"conjunto": name, "n_variables": int(x_train.shape[1]), **scores})
    return rows


def anova_curve(x_train, y_train, x_val, y_val, classes: list[str], ks: list[int]) -> list[dict]:
    """F1 en validación al conservar las k variables con mayor F de ANOVA."""
    return [
        {"k": int(k), **fit_and_score(logistic_pipeline(SelectKBest(f_classif, k=k)),
                                      x_train, y_train, x_val, y_val, classes)}
        for k in ks
    ]


def pca_curve(x_train, y_train, x_val, y_val, classes: list[str], variances: list[float]) -> list[dict]:
    """F1 en validación al proyectar en las componentes que conservan cada fracción de varianza."""
    rows = []
    for variance in variances:
        pipeline = logistic_pipeline(PCA(n_components=variance, svd_solver="full", random_state=SEED))
        scores = fit_and_score(pipeline, x_train, y_train, x_val, y_val, classes)
        n = int(pipeline.named_steps["seleccion"].n_components_)
        rows.append({"varianza": variance, "n_componentes": n, **scores})
    return rows


def anova_ranking(x_train, y_train, names: list[str]) -> list[dict]:
    """Ordena las variables por su F de ANOVA (calculado solo con entrenamiento)."""
    f, _ = f_classif(StandardScaler().fit_transform(x_train), y_train)
    order = np.argsort(-np.nan_to_num(f))
    return [{"variable": names[i], "F": float(f[i])} for i in order]
