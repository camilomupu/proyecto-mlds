"""Entrena y compara las líneas base de EuroSAT en validación."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eurosat_landuse.database import find_dataset_root
from eurosat_landuse.evaluation.metrics import classification_metrics
from eurosat_landuse.preprocessing.features import FEATURES, extract_hog
from eurosat_landuse.preprocessing.splits import SEED
from eurosat_landuse.training.cnn import augment_example, load_images, train_cnn
from eurosat_landuse.visualization.modeling import save_augmentation_examples

RAIZ_REPO = Path(__file__).resolve().parents[2]


def compare_models(train, val, images_train, images_val, mapping, stats, args, output: Path) -> dict:
    """Ajusta la regresión y evalúa tres corridas de la CNN."""
    classes = sorted(mapping, key=mapping.get)
    y_train = train["clase"].map(mapping).to_numpy(dtype=np.int64)
    y_val = val["clase"].map(mapping).to_numpy(dtype=np.int64)

    print("Extrayendo características HOG y entrenando la regresión logística…", flush=True)
    x_train = np.column_stack((train[FEATURES].to_numpy(), extract_hog(images_train)))
    x_val = np.column_stack((val[FEATURES].to_numpy(), extract_hog(images_val)))
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    logistic.fit(x_train, y_train)
    results = {"regresion_logistica": classification_metrics(y_val, logistic.predict(x_val), classes)}
    with (output / "regresion_logistica.pkl").open("wb") as file:
        pickle.dump(logistic, file)

    def run_cnn(name: str, augmentation: bool, batch_normalization: bool = False) -> dict:
        print(f"\n{name}", flush=True)
        checkpoint = output / f"{name}.keras"
        predictions, history = train_cnn(
            (images_train, y_train),
            (images_val, y_val),
            num_classes=len(classes),
            stats=stats,
            augmentation=augmentation,
            batch_normalization=batch_normalization,
            epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            checkpoint=checkpoint,
        )
        metrics = classification_metrics(y_val, predictions, classes)
        best = max(history, key=lambda row: row["f1_macro_val"])
        saved_scores = (metrics["f1_macro"], metrics["exactitud"])
        best_scores = (best["f1_macro_val"], best["exactitud_val"])
        if not np.allclose(saved_scores, best_scores, rtol=0, atol=1e-6):
            raise RuntimeError(f"Las métricas de {checkpoint.name} no coinciden con la mejor época.")
        return {
            **metrics,
            "mejor_epoca": best["epoca"],
            "epocas_ejecutadas": len(history),
            "aumento": augmentation,
            "batch_normalization": batch_normalization,
            "archivo_modelo": checkpoint.name,
            "historial": history,
        }

    results["cnn_sin_aumento"] = run_cnn("cnn_sin_aumento", augmentation=False)
    results["cnn_con_aumento"] = run_cnn("cnn_con_aumento", augmentation=True)
    use_augmentation = results["cnn_con_aumento"]["f1_macro"] > results["cnn_sin_aumento"]["f1_macro"]
    results["cnn_batch_norm"] = run_cnn("cnn_batch_norm", use_augmentation, batch_normalization=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=RAIZ_REPO / "data/raw",
                        help="Carpeta con las imágenes de EuroSAT.")
    parser.add_argument("--processed-dir", type=Path, default=RAIZ_REPO / "data/processed",
                        help="Carpeta con la partición y las estadísticas de entrenamiento.")
    parser.add_argument("--output-dir", type=Path,
                        help="Nueva carpeta de resultados. Por defecto, modelamiento_keras en --processed-dir.")
    parser.add_argument("--epochs", type=int, default=30,
                        help="Máximo de épocas por CNN (%(default)s).")
    parser.add_argument("--patience", type=int, default=6,
                        help="Épocas sin mejora de F1 macro antes de parar (%(default)s).")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Cantidad de imágenes por lote (%(default)s).")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="En auto usa GPU si TensorFlow la detecta. En cuda exige una GPU.")
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size) < 1:
        parser.error("--epochs, --patience y --batch-size deben ser al menos 1.")

    output = args.output_dir or args.processed_dir / "modelamiento_keras"
    if output.exists():
        parser.error(f"Ya existe {output}. Indica otra carpeta con --output-dir.")

    gpus = tf.config.list_physical_devices("GPU")
    if args.device == "cuda" and not gpus:
        parser.error("TensorFlow no detectó una GPU. Revisa el entorno o usa --device cpu.")
    if args.device == "cpu":
        tf.config.set_visible_devices([], "GPU")
    device = "GPU" if gpus and args.device != "cpu" else "CPU"

    root = find_dataset_root(args.data_dir)
    if root is None:
        parser.error(f"No se encontró EuroSAT en {args.data_dir}. Revisa la guía de datos.")
    processed = args.processed_dir
    required = ("eurosat_clean_split.csv", "normalization_stats.json", "class_mapping.json")
    if any(not (processed / name).is_file() for name in required):
        parser.error("Ejecuta primero python scripts/preprocessing/main.py --no-download.")
    split = pd.read_csv(processed / "eurosat_clean_split.csv")
    train = split[split["particion"] == "train"]
    val = split[split["particion"] == "val"]
    stats = json.loads((processed / "normalization_stats.json").read_text(encoding="utf-8"))
    mapping = json.loads((processed / "class_mapping.json").read_text(encoding="utf-8"))
    if set(train["clase"]) != set(mapping) or set(val["clase"]) != set(mapping):
        parser.error("Entrenamiento y validación deben contener las clases del mapa de etiquetas.")

    print(f"Dispositivo: {device} | Entrenamiento: {len(train)} | Validación: {len(val)}", flush=True)
    images_train = load_images(root, train["ruta"].tolist())
    images_val = load_images(root, val["ruta"].tolist())
    output.parent.mkdir(parents=True, exist_ok=True)
    # La carpeta de resultados aparece cuando están listos los modelos y las métricas.
    with TemporaryDirectory(dir=output.parent, prefix=".entrenamiento-") as temporary:
        run = Path(temporary) / "resultados"
        run.mkdir()
        examples = {}
        for name in ("Highway", "Industrial"):
            index = np.flatnonzero(train["clase"].to_numpy() == name)[0]
            example = (images_train[index], mapping[name])
            examples[name] = [
                augment_example(example, orientation)[0].numpy()
                for orientation in (0, 1, 4, 7)
            ]
        save_augmentation_examples(examples, run / "aumento_eurosat.png")
        results = compare_models(train, val, images_train, images_val, mapping, stats, args, run)
        report = {
            "particion": "val",
            "clases": sorted(mapping, key=mapping.get),
            "n_train": len(train),
            "n_val": len(val),
            "semilla": SEED,
            "epocas_maximas": args.epochs,
            "paciencia": args.patience,
            "tamano_lote": args.batch_size,
            "dispositivo": device,
            "version_tensorflow": tf.__version__,
            "modelos": results,
        }
        (run / "class_mapping.json").write_text(
            json.dumps(mapping, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
        )
        (run / "metricas_validacion.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
        )
        run.rename(output)

    for name, metrics in results.items():
        print(f"{name}: exactitud {metrics['exactitud']:.4f} | F1 macro {metrics['f1_macro']:.4f}")
    print(f"Métricas y modelos en {output}")


if __name__ == "__main__":
    main()
