"""Figuras de arquitectura, aumento y evaluación."""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter


def save_augmentation_examples(examples: dict, output: Path) -> None:
    """Muestra el parche original y tres orientaciones usadas en el aumento."""
    titles = ("Original", "Giro de 90°", "Reflejo horizontal", "Giro y reflejo")
    fig = Figure(figsize=(7.8, 2 * len(examples) + 0.25), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(examples), len(titles), squeeze=False)
    fig.suptitle("Aumento de datos en EuroSAT", fontsize=15)

    for column, title in zip(axes[0], titles):
        column.set_title(title, fontsize=9)
    for row, (label, images) in zip(axes, examples.items()):
        row[0].set_ylabel(label, fontsize=9)
        for axis, image in zip(row, images):
            axis.imshow(image)
            axis.set(xticks=[], yticks=[])
    fig.savefig(output, dpi=160)


def save_cnn_architecture(checkpoint: Path, title: str, output: Path) -> None:
    """Dibuja las capas y dimensiones de la CNN guardada."""
    from keras.saving import load_model

    model = load_model(checkpoint, compile=False)
    image = model.inputs[0]
    layers = [(f"{image.name} (InputLayer)", None, tuple(image.shape))]
    layers.extend(
        (f"{layer.name} ({type(layer).__name__})", tuple(layer.input.shape), tuple(layer.output.shape))
        for layer in model.layers
    )
    fig = Figure(figsize=(7.1, 0.76 * len(layers) + 0.65))
    FigureCanvasAgg(fig)
    fig.suptitle(title, y=0.98, fontsize=15, fontweight="bold")
    axis = fig.add_axes((0.05, 0.025, 0.90, 0.91))
    axis.set(xlim=(0, 1), ylim=(0, len(layers)))
    axis.axis("off")

    left, width = 0.08, 0.84
    for index, (name, input_shape, output_shape) in enumerate(layers):
        y = len(layers) - index - 0.85
        axis.add_patch(Rectangle((left, y), width, 0.72, facecolor="white", edgecolor="#283843"))
        axis.add_patch(Rectangle((left, y + 0.38), width, 0.34, facecolor="#283843"))
        axis.text(0.5, y + 0.55, name, color="white", ha="center", va="center", fontsize=10)
        if input_shape is None:
            axis.text(0.5, y + 0.19, f"Salida  {output_shape}", ha="center", va="center", fontsize=9)
        else:
            axis.vlines(0.5, y, y + 0.38, color="#283843", linewidth=0.8)
            axis.text(0.29, y + 0.19, f"Entrada  {input_shape}", ha="center", va="center", fontsize=9)
            axis.text(0.71, y + 0.19, f"Salida  {output_shape}", ha="center", va="center", fontsize=9)
        if index + 1 < len(layers):
            axis.annotate("", xy=(0.5, y - 0.27), xytext=(0.5, y),
                          arrowprops={"arrowstyle": "->", "color": "#283843", "shrinkA": 0, "shrinkB": 0})
    fig.savefig(output, dpi=160)


def save_learning_curves(histories: dict, output: Path) -> None:
    """Dibuja las curvas de cada corrida y marca la época que se guardó."""
    fig = Figure(figsize=(11, 2.8 * len(histories)), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(histories), 3, squeeze=False)
    panels = (
        ("Pérdida", "perdida_train", "perdida_val"),
        ("Exactitud", "exactitud_train", "exactitud_val"),
        ("F1 macro", "f1_macro_val"),
    )
    for chart_row, (label, history, epoch) in zip(axes, histories.values()):
        epochs = [row["epoca"] for row in history]
        for axis, (title, *metrics) in zip(chart_row, panels):
            for key in metrics:
                if key in history[0]:
                    training = key.endswith("_train")
                    axis.plot(epochs, [row[key] for row in history], marker=".",
                              color="#52799e" if training else "#147d73",
                              label="Entrenamiento" if training else "Validación")
            if epoch is not None:
                axis.axvline(epoch, color="#8b583a", linestyle=":", label=f"Guardada ({epoch})")
            axis.set(title=title, xlabel="Época")
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            axis.grid(axis="y", alpha=0.25)
            axis.legend(loc="best", fontsize=8, frameon=False)
        chart_row[0].set_title(f"{label}\nPérdida")
    fig.savefig(output, dpi=160)


def save_feature_selection(results: dict, output: Path) -> None:
    """Compara el F1 macro de validación según el número de variables y la técnica usada."""
    fig = Figure(figsize=(10.5, 4), layout="constrained")
    FigureCanvasAgg(fig)
    sets_axis, curve_axis = fig.subplots(1, 2, width_ratios=(1, 1.6))

    sets = results["conjuntos"]
    names = [row["conjunto"] for row in sets]
    scores = [row["f1_macro"] for row in sets]
    bars = sets_axis.barh(names, scores, color="#52799e")
    sets_axis.bar_label(bars, [f"{s:.3f}  ({row['n_variables']} var.)" for s, row in zip(scores, sets)],
                        padding=3, fontsize=8)
    sets_axis.set(title="Conjuntos completos", xlabel="F1 macro en validación", xlim=(0, 1.15))
    sets_axis.invert_yaxis()

    anova, pca = results["anova"], results["pca"]
    curve_axis.plot([r["k"] for r in anova], [r["f1_macro"] for r in anova], marker="o",
                    color="#147d73", label="ANOVA F (SelectKBest)")
    curve_axis.plot([r["n_componentes"] for r in pca], [r["f1_macro"] for r in pca], marker="s",
                    color="#8b583a", label="PCA (componentes)")
    complete = next(r for r in sets if r["conjunto"] == results["conjunto_base"])
    curve_axis.axhline(complete["f1_macro"], color="#283843", linestyle=":",
                       label=f"Sin selección ({complete['n_variables']} var.)")
    curve_axis.set(title=f"Selección sobre {results['conjunto_base']}", xlabel="Número de variables",
                   ylabel="F1 macro en validación")
    curve_axis.grid(alpha=0.25)
    curve_axis.legend(fontsize=8, frameon=False)
    fig.savefig(output, dpi=160)


def save_confusion_matrices(matrix: np.ndarray, classes: list[str], title: str, output: Path) -> None:
    """Guarda los conteos y los porcentajes normalizados por clase real."""
    totals = matrix.sum(axis=1, keepdims=True)
    proportions = matrix / totals.clip(min=1)
    fig = Figure(figsize=(15, 6.3), layout="constrained")
    FigureCanvasAgg(fig)
    fig.suptitle(title, fontsize=15)
    counts, rates = fig.subplots(1, 2)
    for axis, values, heading, percentages in (
        (counts, matrix, "Imágenes por celda", False),
        (rates, proportions, "Porcentaje de la clase real", True),
    ):
        maximum = 1 if percentages else max(int(matrix.max()), 1)
        image = axis.imshow(values, cmap="Blues", vmin=0, vmax=maximum)
        axis.set(title=heading, xlabel="Clase predicha", ylabel="Clase real")
        axis.set_xticks(range(len(classes)), classes, rotation=40, ha="right", fontsize=8)
        axis.set_yticks(range(len(classes)), classes, fontsize=8)
        scale = fig.colorbar(image, ax=axis, shrink=0.75)
        if percentages:
            scale.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        for i, j in np.argwhere(values > 0):
            value = values[i, j]
            text = f"{value:.1%}" if percentages else str(value)
            axis.text(j, i, text, ha="center", va="center", fontsize=8,
                      color="white" if value / maximum > 0.55 else "#1f3144")
    fig.savefig(output, dpi=160)
