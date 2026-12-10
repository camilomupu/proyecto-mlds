# Reporte de línea base

Clasificamos parches RGB de EuroSAT de 64 × 64 píxeles en diez categorías de uso del suelo. La partición estratificada con semilla 42 contiene 18.900 imágenes de entrenamiento, 4.050 de validación y 4.050 de prueba.

## Descripción de los modelos

La regresión logística establece una referencia para medir qué aporta la CNN. Entrenamos la misma CNN con y sin aumento, y después añadimos *Batch Normalization* a la variante con mejor F1 macro de validación.

## Variables de entrada

| Modelo | Entrada y configuración |
| --- | --- |
| Regresión logística | Estadísticas de color, brillo y contraste y descriptores HOG de textura y bordes. |
| CNN sin aumento | Píxeles normalizados con estadísticas de entrenamiento. |
| CNN con aumento | La misma arquitectura con giros de 90° y reflejos aleatorios durante el entrenamiento. |
| CNN con *Batch Normalization* | La mejor configuración de aumento por F1 macro, con una capa de normalización después de cada convolución. |

El aumento cambia la orientación del parche y conserva su categoría. En validación usamos las imágenes originales con la misma normalización de píxeles.

## Variable objetivo

La variable `clase` identifica una de las diez categorías de EuroSAT, como `Highway`, `Forest` o `PermanentCrop`. [Definición de los datos](../data/data_definition.md).

## Evaluación del modelo

Las CNN se entrenan en Keras con TensorFlow, usando Adam con una tasa de aprendizaje de 0,001 y lotes de 64 imágenes.

### Parada temprana (`EarlyStopping`)

Cada corrida tiene un máximo de 30 épocas. `EarlyStopping` vigila el F1 macro de validación (`val_f1_macro`). Si pasan seis épocas sin mejora, detiene el entrenamiento. Los pesos de la mejor época se restauran y `ModelCheckpoint` guarda el modelo correspondiente en formato `.keras`.

### Métricas de validación

La exactitud mide la proporción de imágenes clasificadas correctamente. El F1 macro promedia el F1 de las diez clases con el mismo peso para cada una. El *recall* mide qué proporción de las imágenes de una clase se reconoció correctamente. El [script de evaluación](../../scripts/evaluation/main.py) también informa la precisión, el F1 y el número de imágenes por clase.

### Resultados en validación

| Modelo | Aumento | Época guardada | Épocas ejecutadas | Exactitud | F1 macro | *Recall* mínimo |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| Regresión logística | — | — | — | 79,46 % | 0,7877 | 57,07 % |
| CNN sin aumento | No | 25 | 30 | 88,77 % | 0,8837 | 75,20 % |
| **CNN con aumento** | **Sí** | **26** | **30** | **93,60 %** | **0,9340** | **87,47 %** |
| CNN con *Batch Normalization* | Sí | 16 | 22 | 90,99 % | 0,9075 | 79,47 % |

Las CNN simples llegaron al límite de 30 épocas y guardaron los pesos de las épocas 25 y 26. En la variante con *Batch Normalization*, la parada temprana se activó en la época 22, seis épocas después de su mejor F1 macro.

![Pérdida, exactitud y F1 macro por época. Las líneas punteadas indican los modelos guardados.](figures/curvas_aprendizaje.png)

## Análisis de los resultados

La CNN con aumento clasificó correctamente 3.791 de las 4.050 imágenes, 196 más que la CNN sin aumento. En su mejor época, la brecha entre entrenamiento y validación fue de 1,14 puntos porcentuales, frente a 10,06 puntos en la variante sin aumento. Las curvas sugieren que los giros y reflejos redujeron el sobreajuste en esta corrida. Añadir *Batch Normalization* a la variante con aumento dejó la exactitud en 90,99 % y el F1 macro en 0,9075.

![Matriz de confusión de la CNN con aumento, en conteos y porcentajes por clase real](figures/matriz_confusion_cnn_con_aumento.png)

El error más frecuente fue clasificar 32 imágenes de `HerbaceousVegetation` como `PermanentCrop`. En el sentido inverso hubo 20 errores. Las clases con *recall* inferior a 0,90 fueron `Highway` (87,47 %), `HerbaceousVegetation` (88,22 %) y `River` (89,87 %).

## Conclusiones

La CNN con aumento es la referencia para comparar la transferencia de aprendizaje. Su exactitud en validación quedó 1,40 puntos porcentuales por debajo del 95 %. La evaluación de los criterios del charter se hará en prueba cuando se seleccione el modelo. [Criterios del proyecto](../business_understanding/project_charter.md).

## Referencias

- [Definición y preprocesamiento de EuroSAT](../data/data_definition.md).
- [Parada temprana en Keras](https://keras.io/api/callbacks/early_stopping/).
- [Comandos para reproducir el entrenamiento y el informe](../../README.md#-modelamiento-fase-3).
