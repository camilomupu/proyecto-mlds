"""Registra el modelo final en MLflow con su configuración, métricas y reportes.

Crea una corrida en el experimento ``eurosat-landuse`` y una nueva versión del modelo registrado
``eurosat-landuse-clasificador`` con el alias ``produccion``. Por defecto usa un registro local
(``mlflow.db`` y ``mlruns/`` en la raíz, ignorados por git); con MLFLOW_TRACKING_URI se usa
cualquier servidor de MLflow.

    python scripts/deployment/register_mlflow.py
    mlflow ui --backend-store-uri sqlite:///mlflow.db     # tablero en http://127.0.0.1:5000

Requiere haber entrenado y evaluado el modelo (scripts/training/transfer.py y
scripts/evaluation/test.py).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

RAIZ_REPO = Path(__file__).resolve().parents[2]
EXPERIMENTO = "eurosat-landuse"
MODELO_REGISTRADO = "eurosat-landuse-clasificador"
ALIAS = "produccion"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, default=RAIZ_REPO / "data/processed/transferencia_keras",
                        help="Carpeta con el modelo .keras, metricas_validacion.json y metricas_prueba.json.")
    parser.add_argument("--tracking-uri", default=os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{RAIZ_REPO / 'mlflow.db'}"))
    args = parser.parse_args()

    run_dir = args.run_dir
    validacion = json.loads((run_dir / "metricas_validacion.json").read_text(encoding="utf-8"))
    prueba_json = run_dir / "metricas_prueba.json"
    if not prueba_json.is_file():
        parser.error("Falta metricas_prueba.json: evalúa primero el modelo con scripts/evaluation/test.py.")
    prueba = json.loads(prueba_json.read_text(encoding="utf-8"))
    nombre, resultado = next(iter(validacion["modelos"].items()))
    archivo_modelo = run_dir / resultado["modelo_guardado"]

    import keras
    import mlflow
    import numpy as np
    import tensorflow as tf
    from mlflow import MlflowClient
    from mlflow.models import infer_signature

    mlflow.set_tracking_uri(args.tracking_uri)
    if args.tracking_uri.startswith("sqlite:"):
        # Con el registro local, los artefactos van a mlruns/ en la raíz del repositorio.
        if mlflow.get_experiment_by_name(EXPERIMENTO) is None:
            mlflow.create_experiment(EXPERIMENTO, artifact_location=(RAIZ_REPO / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENTO)

    with mlflow.start_run(run_name=nombre) as run:
        config = resultado["configuracion"]
        mlflow.log_params({
            **{k: v for k, v in config.items() if not isinstance(v, (dict, list))},
            "aumento": resultado["aumento"],
            "semilla": validacion["semilla"],
            "tamano_lote": validacion["tamano_lote"],
            "paciencia": validacion["paciencia"],
            "mejor_epoca": resultado["mejor_epoca"],
            "dispositivo": validacion["dispositivo"],
            "version_tensorflow": validacion["version_tensorflow"],
        })
        for fila in resultado["historial"]:  # Curvas por época, visibles en la interfaz de MLflow.
            mlflow.log_metrics({k: v for k, v in fila.items() if k not in ("epoca", "etapa")}, step=fila["epoca"])
        mlflow.log_metrics({
            "val_exactitud": resultado["exactitud"],
            "val_f1_macro": resultado["f1_macro"],
            "val_recall_minimo": min(resultado["recall_por_clase"].values()),
            "test_exactitud": prueba["exactitud"],
            "test_f1_macro": prueba["f1_macro"],
            "test_recall_minimo": min(prueba["recall_por_clase"].values()),
        })
        mlflow.set_tags({"particion_seleccion": "val", "evaluado_en_prueba": "si",
                         "cumple_metas_charter": str(all(g["cumple"] for g in prueba["metas_charter"].values()))})
        for extra in ("class_mapping.json", "metricas_validacion.json", "metricas_prueba.json",
                      "informe_validacion.md", "informe_prueba.md", "curvas_aprendizaje.png",
                      "matriz_confusion_prueba.png"):
            if (run_dir / extra).is_file():
                mlflow.log_artifact(str(run_dir / extra), artifact_path="reportes")

        modelo = keras.saving.load_model(archivo_modelo, compile=False)
        ejemplo = np.zeros((1, 64, 64, 3), dtype=np.uint8)
        info = mlflow.keras.log_model(
            modelo,
            name="modelo",
            registered_model_name=MODELO_REGISTRADO,
            # Firma: entrada uint8 (n, 64, 64, 3) y salida de 10 probabilidades.
            # (Sin input_example: el formato keras de MLflow falla al guardarlo en Windows.)
            signature=infer_signature(ejemplo, np.asarray(modelo(ejemplo, training=False))),
            pip_requirements=[f"tensorflow=={tf.__version__}", f"keras=={keras.__version__}"],
        )

    client = MlflowClient()
    version = info.registered_model_version
    client.set_registered_model_alias(MODELO_REGISTRADO, ALIAS, version)
    print(f"Corrida {run.info.run_id} en el experimento '{EXPERIMENTO}'.")
    print(f"Modelo '{MODELO_REGISTRADO}' versión {version} con alias '{ALIAS}' (models:/{MODELO_REGISTRADO}@{ALIAS}).")
    print(f"Registro: {args.tracking_uri}")


if __name__ == "__main__":
    main()
