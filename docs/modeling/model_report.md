# Reporte del modelo

## Resumen ejecutivo

La CNN con aumento de datos obtuvo el mejor resultado de la fase de modelamiento, con **93,60 % de exactitud** y **0,9340 de F1 macro** en validación. Se guardó el modelo de la época 26 para usarlo como referencia en la comparación con transferencia de aprendizaje. [Resultados de línea base](baseline_models.md).

## Descripción del problema

El objetivo es clasificar parches satelitales RGB de 64 × 64 píxeles en diez categorías de uso del suelo, como bosque, cultivos o zonas residenciales. El clasificador puede apoyar la revisión de imágenes para cartografía y seguimiento territorial. [Project charter](../business_understanding/project_charter.md).

## Descripción del modelo

La CNN incorpora el reescalado y la normalización por canal con estadísticas de entrenamiento. Tiene tres bloques con 16, 32 y 64 filtros. Cada bloque usa una convolución de 3 × 3, ReLU y *max pooling* de 2 × 2. Una capa densa con *softmax* produce las probabilidades por clase. Durante el entrenamiento se aplicaron giros y reflejos para exponer a la red a distintas orientaciones de la misma clase. [Implementación de la CNN](../../src/eurosat_landuse/models/cnn.py).

![Arquitectura de la CNN guardada, con las dimensiones de entrada y salida de cada capa](figures/arquitectura_cnn.png)

## Evaluación del modelo

Se evaluó el modelo de la época 26 sobre 4.050 imágenes de validación. Acertó 3.791 y alcanzó un *recall* de al menos 0,90 en siete de las diez clases. La siguiente tabla presenta el desempeño por clase.

| Clase | Precisión | *Recall* | F1 | Imágenes |
| --- | ---: | ---: | ---: | ---: |
| AnnualCrop | 0,9397 | 0,9356 | 0,9376 | 450 |
| Forest | 0,9695 | 0,9889 | 0,9791 | 450 |
| HerbaceousVegetation | 0,9023 | 0,8822 | 0,8921 | 450 |
| Highway | 0,9318 | 0,8747 | 0,9023 | 375 |
| Industrial | 0,9359 | 0,9733 | 0,9542 | 375 |
| Pasture | 0,9203 | 0,9233 | 0,9218 | 300 |
| PermanentCrop | 0,8571 | 0,9120 | 0,8837 | 375 |
| Residential | 0,9648 | 0,9733 | 0,9690 | 450 |
| River | 0,9258 | 0,8987 | 0,9120 | 375 |
| SeaLake | 0,9955 | 0,9800 | 0,9877 | 450 |

La prueba reservada sigue pendiente. Allí se evaluarán las metas de 95 % de exactitud, F1 macro de 0,95 y *recall* de 0,90 en cada clase. La interpretación tendrá en cuenta que EuroSAT puede contener parches de zonas cercanas repartidos entre las particiones.

## Conclusiones y recomendaciones

- **Transferencia de aprendizaje.** Probar una red preentrenada, entrenar primero el clasificador y después ajustar las últimas capas. Comparar su desempeño con la mejor CNN sobre la misma partición de validación.
- **Análisis de errores por clase.** Revisar las confusiones entre `HerbaceousVegetation` y `PermanentCrop`, y entre `Highway` y `River`. Buscar en las imágenes qué patrones visuales comparten y si los errores se repiten con transferencia de aprendizaje.
- **Estabilidad de los resultados.** Si dos variantes obtienen valores de F1 macro muy cercanos, repetir su entrenamiento con distintas semillas y conservar la misma partición. Así se puede ver si la ventaja se mantiene entre corridas.

La selección final se hará con el F1 macro, la exactitud y el *recall* por clase en validación. El modelo elegido se evaluará en prueba y se registrará en MLflow con su configuración, mapa de clases y métricas.

## Referencias

- [Datos y preprocesamiento](../data/data_definition.md).
- [Curvas de aprendizaje y matriz de confusión](baseline_models.md#análisis-de-los-resultados).
