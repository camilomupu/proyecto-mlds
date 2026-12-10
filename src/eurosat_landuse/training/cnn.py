"""Prepara lotes de imágenes y entrena la CNN con parada temprana."""

from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from eurosat_landuse.models.cnn import build_cnn
from eurosat_landuse.preprocessing.images import read_image
from eurosat_landuse.preprocessing.splits import SEED


def load_images(root: Path, paths: list[str]) -> np.ndarray:
    """Lee en memoria los parches RGB de 64 × 64 en el orden indicado."""
    images = np.empty((len(paths), 64, 64, 3), dtype=np.uint8)
    for index, path in enumerate(paths):
        image = read_image(root / path)
        if image.shape != (64, 64, 3):
            raise ValueError(f"Tamaño inesperado en {root / path}: {image.shape}.")
        images[index] = image
    return images


def augment_example(example, random_value):
    """Elige una de las ocho orientaciones por giro y reflexión."""
    image, label = example
    orientation = tf.cast(random_value % 8, tf.int32)
    image = tf.image.rot90(image, k=orientation % 4)
    image = tf.cond(orientation >= 4, lambda: tf.image.flip_left_right(image), lambda: image)
    return image, label


def training_batches(images, labels, batch_size: int, augmentation: bool) -> tf.data.Dataset:
    """Mezcla las imágenes de entrenamiento y renueva el aumento en cada época."""
    dataset = tf.data.Dataset.from_tensor_slices((images, labels))
    dataset = dataset.shuffle(len(images), seed=SEED)
    if augmentation:
        orientations = tf.data.Dataset.random(seed=SEED, rerandomize_each_iteration=True)
        dataset = tf.data.Dataset.zip((dataset, orientations))
        dataset = dataset.map(augment_example, num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


@keras.saving.register_keras_serializable(package="eurosat")
class MacroF1(keras.metrics.F1Score):
    """Calcula el F1 macro con una única predicción de clase por imagen."""

    def update_state(self, y_true, y_pred, sample_weight=None):
        num_classes = y_pred.shape[-1]
        actual = keras.ops.one_hot(keras.ops.reshape(y_true, (-1,)), num_classes)
        predicted = keras.ops.one_hot(keras.ops.argmax(y_pred, axis=-1), num_classes)
        return super().update_state(actual, predicted, sample_weight)


def fit_model(
    model: keras.Model,
    train: tuple[np.ndarray, np.ndarray],
    val: tuple[np.ndarray, np.ndarray],
    *,
    learning_rate: float,
    augmentation: bool,
    epochs: int,
    patience: int,
    batch_size: int,
    checkpoint: Path,
    initial_best: float | None = None,
    first_epoch: int = 0,
) -> list[dict]:
    """Compila y entrena ``model`` con parada temprana por F1 macro de validación.

    ``ModelCheckpoint`` guarda en ``checkpoint`` la mejor época. Con ``initial_best`` solo
    sobrescribe el archivo si supera ese F1 (sirve para encadenar etapas de entrenamiento);
    ``first_epoch`` continúa la numeración de épocas de una etapa anterior.
    """
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="exactitud"),
                 MacroF1(average="macro", name="f1_macro")],
    )
    train_data = training_batches(*train, batch_size, augmentation)
    val_data = tf.data.Dataset.from_tensor_slices(val).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    selection = {"monitor": "val_f1_macro", "mode": "max"}
    result = model.fit(
        train_data,
        validation_data=val_data,
        epochs=epochs,
        shuffle=False,  # training_batches ya mezcla las imágenes de entrenamiento.
        callbacks=[
            keras.callbacks.EarlyStopping(**selection, patience=patience, restore_best_weights=True),
            keras.callbacks.ModelCheckpoint(checkpoint, **selection, save_best_only=True,
                                            initial_value_threshold=initial_best),
        ],
        verbose=2,
    )
    return [
        {
            "epoca": first_epoch + epoch + 1,
            "perdida_train": float(result.history["loss"][epoch]),
            "perdida_val": float(result.history["val_loss"][epoch]),
            "exactitud_train": float(result.history["exactitud"][epoch]),
            "exactitud_val": float(result.history["val_exactitud"][epoch]),
            "f1_macro_val": float(result.history["val_f1_macro"][epoch]),
        }
        for epoch in range(len(result.epoch))
    ]


def train_cnn(
    train: tuple[np.ndarray, np.ndarray],
    val: tuple[np.ndarray, np.ndarray],
    *,
    num_classes: int,
    stats: dict,
    augmentation: bool,
    batch_normalization: bool,
    epochs: int,
    patience: int,
    batch_size: int,
    checkpoint: Path,
) -> tuple[np.ndarray, list[dict]]:
    """Entrena la CNN y devuelve el historial y las predicciones del modelo guardado."""
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)
    model = build_cnn(num_classes, stats, batch_normalization)
    history = fit_model(model, train, val, learning_rate=0.001, augmentation=augmentation,
                        epochs=epochs, patience=patience, batch_size=batch_size, checkpoint=checkpoint)
    best_model = keras.saving.load_model(checkpoint, compile=False)
    predictions = best_model.predict(val[0], batch_size=batch_size, verbose=0).argmax(axis=1)
    return predictions, history
