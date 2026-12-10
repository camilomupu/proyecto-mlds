"""Entrena el modelo de transferencia de aprendizaje (EfficientNetB0 preentrenada en ImageNet).

Usa la misma partición, aumento y criterio de selección (F1 macro de validación) que las CNN
de scripts/training/main.py, para que la comparación sea directa. Requiere los archivos de
data/processed/ que genera scripts/preprocessing/main.py.

    python scripts/training/transfer.py
    python scripts/evaluation/main.py --metrics data/processed/transferencia_keras/metricas_validacion.json

La primera vez Keras descarga los pesos de ImageNet (unos 16 MB).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import tensorflow as tf

from eurosat_landuse.database import find_dataset_root
from eurosat_landuse.evaluation.metrics import classification_metrics
from eurosat_landuse.preprocessing.splits import SEED
from eurosat_landuse.training.cnn import load_images
from eurosat_landuse.training.transfer import train_transfer

RAIZ_REPO = Path(__file__).resolve().parents[2]
NOMBRE = "transferencia_efficientnetb0"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=RAIZ_REPO / "data/raw")
    parser.add_argument("--processed-dir", type=Path, default=RAIZ_REPO / "data/processed")
    parser.add_argument("--output-dir", type=Path,
                        help="Nueva carpeta de resultados. Por defecto, transferencia_keras en --processed-dir.")
    parser.add_argument("--image-size", type=int, default=96,
                        help="Lado al que se amplía el parche de 64 px (%(default)s).")
    parser.add_argument("--head-epochs", type=int, default=5, help="Épocas máx. de la etapa 1 (%(default)s).")
    parser.add_argument("--fine-epochs", type=int, default=15, help="Épocas máx. de la etapa 2 (%(default)s).")
    parser.add_argument("--unfreeze-layers", type=int, default=60,
                        help="Capas finales de la base que se ajustan en la etapa 2 (%(default)s).")
    parser.add_argument("--patience", type=int, default=4, help="Épocas sin mejora antes de parar (%(default)s).")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    output = args.output_dir or args.processed_dir / "transferencia_keras"
    if output.exists():
        parser.error(f"Ya existe {output}. Indica otra carpeta con --output-dir.")
    root = find_dataset_root(args.data_dir)
    processed = args.processed_dir
    if root is None or not (processed / "eurosat_clean_split.csv").is_file():
        parser.error("Faltan datos. Ejecuta primero python scripts/preprocessing/main.py.")

    split = pd.read_csv(processed / "eurosat_clean_split.csv")
    mapping = json.loads((processed / "class_mapping.json").read_text(encoding="utf-8"))
    classes = sorted(mapping, key=mapping.get)
    train = split[split["particion"] == "train"]
    val = split[split["particion"] == "val"]
    y_train = train["clase"].map(mapping).to_numpy(dtype=np.int64)
    y_val = val["clase"].map(mapping).to_numpy(dtype=np.int64)

    device = "GPU" if tf.config.list_physical_devices("GPU") else "CPU"
    print(f"Dispositivo: {device} | Entrenamiento: {len(train)} | Validación: {len(val)}", flush=True)
    images_train = load_images(root, train["ruta"].tolist())
    images_val = load_images(root, val["ruta"].tolist())

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".transferencia-") as temporary:
        run = Path(temporary) / "resultados"
        run.mkdir()
        start = time.perf_counter()
        predictions, history, details = train_transfer(
            (images_train, y_train), (images_val, y_val),
            num_classes=len(classes), image_size=args.image_size, head_epochs=args.head_epochs,
            fine_epochs=args.fine_epochs, unfreeze_layers=args.unfreeze_layers, patience=args.patience,
            batch_size=args.batch_size, checkpoint=run / f"{NOMBRE}.keras",
        )
        minutes = (time.perf_counter() - start) / 60
        metrics = classification_metrics(y_val, predictions, classes)
        best = max(history, key=lambda row: row["f1_macro_val"])
        if not np.isclose(metrics["f1_macro"], best["f1_macro_val"], rtol=0, atol=1e-6):
            raise RuntimeError("Las métricas del modelo guardado no coinciden con la mejor época.")

        report = {
            "particion": "val",
            "clases": classes,
            "n_train": len(train),
            "n_val": len(val),
            "semilla": SEED,
            "paciencia": args.patience,
            "tamano_lote": args.batch_size,
            "dispositivo": device,
            "version_tensorflow": tf.__version__,
            "minutos_entrenamiento": round(minutes, 1),
            "modelos": {
                NOMBRE: {
                    **metrics,
                    "mejor_epoca": best["epoca"],
                    "etapa_mejor_epoca": best["etapa"],
                    "epocas_ejecutadas": len(history),
                    "aumento": True,
                    # Sin "archivo_modelo": el diagrama de capas de evaluation/main.py es para las CNN.
                    "modelo_guardado": f"{NOMBRE}.keras",
                    "configuracion": details,
                    "historial": history,
                },
            },
        }
        (run / "class_mapping.json").write_text(json.dumps(mapping, indent=2) + "\n", encoding="utf-8")
        (run / "metricas_validacion.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        run.rename(output)

    print(f"{NOMBRE}: exactitud {metrics['exactitud']:.4f} | F1 macro {metrics['f1_macro']:.4f} | "
          f"mejor época {best['epoca']} ({best['etapa']}) | {minutes:.1f} min")
    print(f"Métricas y modelo en {output}")


if __name__ == "__main__":
    main()
