"""Entrena el modelo de transferencia en dos etapas: cabeza y ajuste fino."""

from pathlib import Path

import keras
import numpy as np

from eurosat_landuse.models.transfer import build_transfer, unfreeze_top
from eurosat_landuse.preprocessing.splits import SEED
from eurosat_landuse.training.cnn import fit_model


def train_transfer(
    train: tuple[np.ndarray, np.ndarray],
    val: tuple[np.ndarray, np.ndarray],
    *,
    num_classes: int,
    image_size: int,
    head_epochs: int,
    fine_epochs: int,
    unfreeze_layers: int,
    patience: int,
    batch_size: int,
    checkpoint: Path,
    head_lr: float = 1e-3,
    fine_lr: float = 1e-4,
) -> tuple[np.ndarray, list[dict], dict]:
    """Entrena y devuelve (predicciones en validación, historial, detalles de la configuración).

    1. **Cabeza**: la base preentrenada queda congelada y solo se ajusta la capa de salida.
       Así los gradientes grandes del clasificador aleatorio no destruyen los rasgos de ImageNet.
    2. **Ajuste fino**: se liberan las últimas ``unfreeze_layers`` capas de la base y se sigue con
       una tasa de aprendizaje diez veces menor. El archivo guardado solo se reemplaza si el
       F1 macro de validación supera al mejor de la primera etapa.

    Ambas etapas usan el mismo aumento (giros de 90° y reflejos) y la misma parada temprana.
    """
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)
    model, base = build_transfer(num_classes, image_size)
    common = {"augmentation": True, "patience": patience, "batch_size": batch_size, "checkpoint": checkpoint}

    print(f"Etapa 1: cabeza ({head_epochs} épocas máx., lr {head_lr})", flush=True)
    head = fit_model(model, train, val, learning_rate=head_lr, epochs=head_epochs, **common)
    best_head = max(row["f1_macro_val"] for row in head)

    trainable = unfreeze_top(base, unfreeze_layers)
    print(f"Etapa 2: ajuste fino de {trainable} capas ({fine_epochs} épocas máx., lr {fine_lr})", flush=True)
    fine = fit_model(model, train, val, learning_rate=fine_lr, epochs=fine_epochs,
                     initial_best=best_head, first_epoch=len(head), **common)

    history = [{**row, "etapa": "cabeza"} for row in head] + [{**row, "etapa": "ajuste_fino"} for row in fine]
    best_model = keras.saving.load_model(checkpoint, compile=False)
    predictions = best_model.predict(val[0], batch_size=batch_size, verbose=0).argmax(axis=1)
    details = {
        "base": base.name,
        "pesos": "imagenet",
        "tamano_entrada": image_size,
        "epocas_cabeza": len(head),
        "epocas_ajuste_fino": len(fine),
        "capas_liberadas": unfreeze_layers,
        "capas_con_pesos_entrenables": trainable,
        "tasa_cabeza": head_lr,
        "tasa_ajuste_fino": fine_lr,
        "parametros_totales": int(best_model.count_params()),
    }
    return predictions, history, details
