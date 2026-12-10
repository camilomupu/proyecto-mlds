"""Genera el informe y las figuras de la comparación en validación."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eurosat_landuse.evaluation.metrics import metrics_from_confusion
from eurosat_landuse.visualization.modeling import (
    save_cnn_architecture,
    save_confusion_matrices,
    save_learning_curves,
)

RAIZ_REPO = Path(__file__).resolve().parents[2]
NOMBRES_MODELOS = {
    "regresion_logistica": "Regresión logística",
    "cnn_sin_aumento": "CNN sin aumento",
    "cnn_con_aumento": "CNN con aumento",
    "cnn_batch_norm": "CNN con Batch Normalization",
    "transferencia_efficientnetb0": "Transferencia (EfficientNetB0)",
}


def format_decimal(value: float, places: int) -> str:
    """Usa coma decimal en el informe."""
    return f"{value:.{places}f}".replace(".", ",")


def summary_row(name: str, results: dict) -> str:
    """Resume una corrida con el recall más bajo entre las clases."""
    epoch = results.get("mejor_epoca", "—")
    augmentation = {True: "Sí", False: "No", None: "—"}[results.get("aumento")]
    worst_recall = min(results["recall_por_clase"].values())
    label = NOMBRES_MODELOS.get(name, name)
    return (
        f"| {label} | {augmentation} | {epoch} | {format_decimal(results['exactitud'] * 100, 2)} % | "
        f"{format_decimal(results['f1_macro'], 4)} | {format_decimal(worst_recall * 100, 2)} % |"
    )


def write_report(run: dict, output: Path) -> None:
    """Guarda la comparación, el desglose por clase y las figuras de validación."""
    classes = run["clases"]
    models = run["modelos"]
    histories = {
        name: (NOMBRES_MODELOS.get(name, name), result["historial"], result.get("mejor_epoca"))
        for name, result in models.items()
        if result.get("historial")
    }

    summary = [
        "| Modelo | Aumento | Época del modelo | Exactitud | F1 macro | Recall mínimo |",
        "| --- | :---: | ---: | ---: | ---: | ---: |",
        *(summary_row(name, result) for name, result in models.items()),
    ]
    n_train = f"{run['n_train']:,}".replace(",", ".")
    n_val = f"{run['n_val']:,}".replace(",", ".")
    lines = [
        "# Resultados de validación",
        "",
        f"Entrenamiento con {n_train} imágenes y validación con {n_val}.",
        "",
        *summary,
    ]
    if (output / "aumento_eurosat.png").is_file():
        lines += ["", "[Ejemplos de aumento de datos](aumento_eurosat.png)"]
    if histories:
        best_cnn = max(histories, key=lambda name: models[name]["f1_macro"])
        label = NOMBRES_MODELOS.get(best_cnn, best_cnn)
        lines += ["", f"El F1 macro más alto entre las CNN corresponde a **{label}**."]
        curves = "curvas_aprendizaje.png"
        save_learning_curves(histories, output / curves)
        lines += ["", f"![Curvas de entrenamiento y validación]({curves})"]

    lines += [
        "",
        "Las filas de cada matriz indican la clase real. Las columnas muestran la clase predicha.",
        "Los porcentajes de la derecha se calculan sobre el total de cada clase real.",
    ]
    architectures = set()
    for name, result in models.items():
        label = NOMBRES_MODELOS.get(name, name)
        matrix = np.asarray(result["matriz_confusion"])
        figure = f"matriz_confusion_{name}.png"
        save_confusion_matrices(matrix, classes, label, output / figure)

        lines += ["", f"## {label}", ""]
        if checkpoint := result.get("archivo_modelo"):
            batch_norm = result["batch_normalization"]
            architecture = "arquitectura_cnn_batch_norm.png" if batch_norm else "arquitectura_cnn.png"
            if architecture not in architectures:
                title = "CNN con Batch Normalization" if batch_norm else "CNN de EuroSAT"
                save_cnn_architecture(output / checkpoint, title, output / architecture)
                architectures.add(architecture)
            lines += [f"[Diagrama de capas y dimensiones]({architecture})", ""]

        # Si el JSON solo guarda la matriz, reconstruimos las métricas por clase.
        per_class = result.get("reporte_por_clase") or metrics_from_confusion(matrix, classes)["reporte_por_clase"]
        lines += [
            f"![Matrices de confusión de {label}]({figure})",
            "",
            "| Clase | Precisión | Recall | F1 | Imágenes |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for cls in classes:
            row = per_class[cls]
            scores = " | ".join(format_decimal(row[key], 4) for key in ("precision", "recall", "f1"))
            lines.append(f"| {cls} | {scores} | {row['soporte']} |")

        errors = matrix.copy()
        np.fill_diagonal(errors, 0)
        real, predicted = np.unravel_index(errors.argmax(), errors.shape)
        if errors[real, predicted]:
            count = errors[real, predicted]
            rate = count / matrix[real].sum()
            lines += [
                "",
                f"La confusión más frecuente fue **{classes[real]} → {classes[predicted]}** "
                f"({count} imágenes, {format_decimal(rate * 100, 1)} % de la clase real).",
            ]

    report = output / "informe_validacion.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(summary))
    print(f"\nInforme y figuras en {output}")


def main() -> None:
    """Lee los resultados del entrenamiento y genera el informe de validación."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path,
                        default=RAIZ_REPO / "data/processed/modelamiento_keras/metricas_validacion.json",
                        help="Ruta al JSON generado por el entrenamiento.")
    args = parser.parse_args()
    if not args.metrics.is_file():
        parser.error("No se encontró el JSON de métricas. Completa primero el entrenamiento.")

    run = json.loads(args.metrics.read_text(encoding="utf-8"))
    write_report(run, args.metrics.parent)


if __name__ == "__main__":
    main()
