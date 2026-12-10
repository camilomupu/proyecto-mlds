"""Red convolucional para clasificar parches RGB de EuroSAT."""

import keras
import numpy as np
from keras import layers


def build_cnn(num_classes: int, stats: dict, batch_normalization: bool = False) -> keras.Model:
    """Construye la CNN con la normalización de píxeles dentro del modelo."""
    model = keras.Sequential(name="cnn_eurosat")
    model.add(keras.Input(shape=(64, 64, 3), dtype="uint8", name="imagen_rgb"))
    model.add(layers.Rescaling(1 / 255))
    model.add(layers.Normalization(mean=stats["mean"], variance=np.square(stats["std"]).tolist()))

    for filters in (16, 32, 64):
        model.add(layers.Conv2D(filters, 3, padding="same", use_bias=not batch_normalization))
        if batch_normalization:
            model.add(layers.BatchNormalization())
        model.add(layers.ReLU())
        model.add(layers.MaxPooling2D(2))

    model.add(layers.Flatten())
    model.add(layers.Dense(num_classes, activation="softmax"))
    return model
