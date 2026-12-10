"""Evalúa el modelo final en la partición de prueba reservada y lo contrasta con las metas del charter.

La prueba se usa una sola vez, después de elegir el modelo con validación. Por eso el script
se niega a sobrescribir un resultado anterior: repetir la evaluación para "mejorar" la cifra
convertiría la prueba en otra validación.

    python scripts/evaluation/test.py --model data/processed/transferencia_keras/transferencia_efficientnetb0.keras

Escribe metricas_prueba.json, informe_prueba.md y la matriz de confusión junto al modelo.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from eurosat_landuse.database import find_dataset_root
from eurosat_landuse.evaluation.metrics import classification_metrics
from eurosat_landuse.training.cnn import MacroF1, load_images  # noqa: F401 - registra MacroF1
from eurosat_landuse.visualization.modeling import save_confusion_matrices

RAIZ_REPO = Path(__file__).resolve().parents[2]
# Criterios de éxito del project charter.
METAS = {"exactitud": 0.95, "f1_macro": 0.95, "recall_minimo": 0.90}


def pct(value: float) -> str:
    return f"{value * 100:.2f}".replace(".", ",") + " %"


def dec(value: float) -> str:
    return f"{value:.4f}".replace(".", ",")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True, help="Modelo .keras seleccionado en validación.")
    parser.add_argument("--name", default="Modelo final", help="Nombre para el informe.")
    parser.add_argument("--data-dir", type=Path, default=RAIZ_REPO / "data/raw")
    parser.add_argument("--processed-dir", type=Path, default=RAIZ_REPO / "data/processed")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    out = args.model.parent
    if (out / "metricas_prueba.json").exists():
        parser.error(f"Ya existe {out / 'metricas_prueba.json'}: la prueba se evalúa una sola vez.")
    root = find_dataset_root(args.data_dir)
    if root is None or not args.model.is_file():
        parser.error("Falta el modelo o las imágenes de EuroSAT.")

    split = pd.read_csv(args.processed_dir / "eurosat_clean_split.csv")
    mapping = json.loads((args.processed_dir / "class_mapping.json").read_text(encoding="utf-8"))
    classes = sorted(mapping, key=mapping.get)
    test = split[split["particion"] == "test"]
    y_test = test["clase"].map(mapping).to_numpy(dtype=np.int64)

    model = keras.saving.load_model(args.model, compile=False)
    probabilities = model.predict(load_images(root, test["ruta"].tolist()), batch_size=args.batch_size, verbose=0)
    metrics = classification_metrics(y_test, probabilities.argmax(axis=1), classes)
    recall_min = min(metrics["recall_por_clase"].values())
    obtained = {"exactitud": metrics["exactitud"], "f1_macro": metrics["f1_macro"], "recall_minimo": recall_min}
    goals = {k: {"meta": v, "obtenido": obtained[k], "cumple": obtained[k] >= v} for k, v in METAS.items()}

    figure = "matriz_confusion_prueba.png"
    save_confusion_matrices(np.asarray(metrics["matriz_confusion"]), classes, f"{args.name} · prueba", out / figure)
    result = {"particion": "test", "n_test": len(test), "modelo": args.model.name, "nombre": args.name,
              **metrics, "metas_charter": goals}
    (out / "metricas_prueba.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                                              encoding="utf-8")

    label = {"exactitud": "Exactitud", "f1_macro": "F1 macro", "recall_minimo": "Recall mínimo por clase"}
    lines = [
        f"# Evaluación en prueba: {args.name}", "",
        f"{len(test):,} imágenes de prueba que no se usaron para entrenar ni para elegir el modelo.".replace(",", "."),
        "", "| Criterio | Meta | Obtenido | ¿Cumple? |", "| --- | ---: | ---: | :---: |",
        *(f"| {label[k]} | {pct(g['meta']) if k != 'f1_macro' else dec(g['meta'])} | "
          f"{pct(g['obtenido']) if k != 'f1_macro' else dec(g['obtenido'])} | {'Sí' if g['cumple'] else 'No'} |"
          for k, g in goals.items()),
        "", f"![Matriz de confusión en prueba]({figure})", "",
        "| Clase | Precisión | Recall | F1 | Imágenes |", "| --- | ---: | ---: | ---: | ---: |",
        *(f"| {c} | {dec(r['precision'])} | {dec(r['recall'])} | {dec(r['f1'])} | {r['soporte']} |"
          for c, r in metrics["reporte_por_clase"].items()),
    ]
    (out / "informe_prueba.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[4:8]))
    print(f"Resultados en {out}")


if __name__ == "__main__":
    main()
