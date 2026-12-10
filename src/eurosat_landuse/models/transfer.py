"""Clasificador de EuroSAT sobre una red preentrenada en ImageNet (transferencia de aprendizaje)."""

import keras
from keras import layers

BACKBONE = "EfficientNetB0"


def build_transfer(num_classes: int, image_size: int = 96, dropout: float = 0.2) -> tuple[keras.Model, keras.Model]:
    """Construye EfficientNetB0 preentrenada + cabeza de clasificación; devuelve (modelo, base).

    La entrada es el parche original uint8 de 64 × 64. El modelo lo amplía a ``image_size``
    (las redes de ImageNet se entrenaron con imágenes más grandes y extraen mejores rasgos así)
    y EfficientNet aplica internamente su propia normalización, por eso no se usan aquí las
    estadísticas de EuroSAT. La base queda congelada; ``unfreeze_top`` la libera después.
    """
    base = keras.applications.EfficientNetB0(
        include_top=False, weights="imagenet", input_shape=(image_size, image_size, 3), pooling="avg",
    )
    base.trainable = False

    inputs = keras.Input(shape=(64, 64, 3), dtype="uint8", name="imagen_rgb")
    x = layers.Resizing(image_size, image_size, interpolation="bilinear", name="ampliacion")(inputs)
    # training=False mantiene la BatchNormalization de la base en modo inferencia también al
    # ajustarla, como recomienda la guía de Keras para transferencia de aprendizaje.
    x = base(x, training=False)
    x = layers.Dropout(dropout, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="clasificador")(x)
    return keras.Model(inputs, outputs, name="transferencia_eurosat"), base


def unfreeze_top(base: keras.Model, n_layers: int) -> int:
    """Libera las últimas ``n_layers`` capas de la base, salvo BatchNormalization; devuelve cuántas."""
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    trainable = 0
    for layer in base.layers[-n_layers:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        elif layer.weights:
            trainable += 1
    return trainable
