"""Métricas de clasificación con un orden de clases común."""

import numpy as np
from sklearn.metrics import confusion_matrix


def metrics_from_confusion(matrix: np.ndarray, classes: list[str]) -> dict:
    """Resume los aciertos y errores de la matriz para cada clase."""
    matrix = np.asarray(matrix)
    correct = matrix.diagonal()
    actual = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    precision = correct / predicted.clip(min=1)
    recall = correct / actual.clip(min=1)
    f1 = 2 * correct / (actual + predicted).clip(min=1)
    return {
        "exactitud": float(correct.sum() / actual.sum()),
        "f1_macro": float(f1.mean()),
        "recall_por_clase": dict(zip(classes, recall.tolist())),
        "reporte_por_clase": {
            name: {"precision": float(p), "recall": float(r), "f1": float(f), "soporte": int(n)}
            for name, p, r, f, n in zip(classes, precision, recall, f1, actual)
        },
        "matriz_confusion": matrix.tolist(),
    }


def classification_metrics(labels: np.ndarray, predictions: np.ndarray, classes: list[str]) -> dict:
    """Calcula la matriz de confusión y las métricas globales y por clase."""
    matrix = confusion_matrix(labels, predictions, labels=range(len(classes)))
    return metrics_from_confusion(matrix, classes)
