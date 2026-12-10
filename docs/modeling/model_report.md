# Reporte del modelo final

## Resumen ejecutivo

El modelo final es una **EfficientNetB0 preentrenada en ImageNet y ajustada a EuroSAT** (transferencia de aprendizaje). Se eligió por tener el mayor F1 macro en validación entre los cinco modelos comparados, y después se evaluó una sola vez en las 4.050 imágenes de prueba reservadas:

| Criterio del charter | Meta | Prueba | ¿Cumple? |
| --- | ---: | ---: | :---: |
| Exactitud | 95 % | **96,35 %** | Sí |
| F1 macro | 0,95 | **0,9620** | Sí |
| *Recall* mínimo por clase | 0,90 | **0,8987** (`PermanentCrop`) | No, por una imagen |

Cumple dos de las tres metas. El *recall* de `PermanentCrop` fue 337/375; con 338 aciertos habría llegado a 0,90. [Comparación de modelos](baseline_models.md).

## Descripción del problema

El objetivo es clasificar parches satelitales RGB de 64 × 64 píxeles (Sentinel-2, unos 10 m por píxel) en diez categorías de uso del suelo, como bosque, cultivos o zonas residenciales. El clasificador puede apoyar la revisión de imágenes para cartografía y seguimiento territorial. [Project charter](../business_understanding/project_charter.md).

## Descripción del modelo

**Arquitectura.** El modelo recibe el parche original (`uint8`, 64 × 64 × 3) y:

1. Lo amplía a 96 × 96 px con interpolación bilineal. EfficientNetB0 se entrenó con imágenes de 224 px; con 64 px sus mapas de rasgos quedarían demasiado pequeños tras las reducciones de resolución.
2. Lo pasa por **EfficientNetB0** sin su clasificador original. La red aplica internamente la normalización de ImageNet y termina en un *global average pooling* que produce un vector de 1.280 rasgos.
3. Aplica *dropout* de 0,2 y una capa densa con *softmax* para las diez clases.

Tiene 4,06 millones de parámetros. [Implementación](../../src/eurosat_landuse/models/transfer.py).

**Entrenamiento en dos etapas** ([código](../../src/eurosat_landuse/training/transfer.py)):

| Etapa | Qué se entrena | Tasa de aprendizaje | Épocas | Mejor F1 macro en validación |
| --- | --- | ---: | ---: | ---: |
| 1. Cabeza | Solo la capa de salida; la base queda congelada | 0,001 | 5 | 0,9205 |
| 2. Ajuste fino | Además, las últimas 60 capas de la base (20 con pesos; las de *Batch Normalization* siguen congeladas) | 0,0001 | 14 (parada temprana) | **0,9586** |

Entrenar primero solo la cabeza evita que los gradientes del clasificador recién inicializado deformen los rasgos de ImageNet; luego el ajuste fino adapta las capas más específicas a las texturas de EuroSAT. Ambas etapas usan Adam, lotes de 64, el mismo aumento que la CNN (giros de 90° y reflejos, solo en entrenamiento) y parada temprana con paciencia de 4 épocas sobre el F1 macro de validación. Se guardó la época 15 (décima del ajuste fino).

**Por qué este modelo y no la CNN propia.** Con la misma partición, aumento y criterio de selección:

| Modelo | Exactitud (val.) | F1 macro (val.) | *Recall* mínimo (val.) |
| --- | ---: | ---: | ---: |
| Regresión logística (color + HOG) | 79,46 % | 0,7877 | 57,07 % |
| CNN con aumento (mejor CNN propia) | 93,60 % | 0,9340 | 87,47 % |
| **Transferencia (EfficientNetB0)** | **96,00 %** | **0,9586** | **90,13 %** |

## Evaluación del modelo

**Procedimiento.** La partición de prueba (15 %, estratificada, semilla 42) no se usó para entrenar, ajustar hiperparámetros ni elegir el modelo. Se evaluó una sola vez, con el modelo ya elegido; el [script](../../scripts/evaluation/test.py) se niega a repetir la evaluación para que la cifra no se convierta en otra validación.

**Resultados globales.** Acertó 3.902 de 4.050 imágenes: 96,35 % de exactitud y 0,9620 de F1 macro. Son algo mejores que en validación (96,00 % y 0,9586), lo que indica que la selección por validación no sobreestimó el desempeño.

| Clase | Precisión | *Recall* | F1 | Imágenes |
| --- | ---: | ---: | ---: | ---: |
| AnnualCrop | 0,9468 | 0,9489 | 0,9478 | 450 |
| Forest | 0,9888 | 0,9800 | 0,9844 | 450 |
| HerbaceousVegetation | 0,9515 | 0,9600 | 0,9558 | 450 |
| Highway | 0,9284 | 0,9680 | 0,9478 | 375 |
| Industrial | 0,9762 | 0,9840 | 0,9801 | 375 |
| Pasture | 0,9283 | 0,9500 | 0,9390 | 300 |
| PermanentCrop | 0,9493 | **0,8987** | 0,9233 | 375 |
| Residential | 0,9867 | 0,9889 | 0,9878 | 450 |
| River | 0,9754 | 0,9520 | 0,9636 | 375 |
| SeaLake | 0,9889 | 0,9911 | 0,9900 | 450 |

![Matriz de confusión en prueba, en conteos y en porcentaje de la clase real](figures/matriz_confusion_prueba_transferencia.png)

**Errores principales.** Los cuatro más frecuentes coinciden con los pares de clases que el EDA identificó como más parecidos:

- `PermanentCrop` → `AnnualCrop` (14) y `AnnualCrop` → `PermanentCrop` (10): son cultivos con textura de parcelas similar; el EDA los señaló como el par más cercano.
- `PermanentCrop` → `HerbaceousVegetation` (13): el mismo par de clases, en sentido inverso, fue la confusión principal de la CNN propia.
- `River` → `Highway` (14): ambos son elementos lineales que cruzan el parche.

`PermanentCrop` concentra el problema: 38 de sus 375 imágenes se clasifican mal, repartidas entre otras dos clases de vegetación.

**Limitación.** La partición es aleatoria, así que parches vecinos de la misma zona pueden quedar en entrenamiento y en prueba (fuga espacial). La exactitud real sobre zonas nuevas podría ser algo menor.

## Conclusiones y recomendaciones

- **El modelo cumple los objetivos principales** (exactitud y F1 macro ≥ 0,95 en prueba) y mejora 2,40 puntos de exactitud de validación sobre la mejor CNN propia. Queda listo para el despliegue de la fase 4.
- **`PermanentCrop` es el punto débil.** Para subir su *recall* sin tocar la prueba (que ya se usó): ampliar la entrada a 128 px o ajustar más capas de la base, ponderar esa clase en la pérdida, o ajustar el umbral de decisión entre los cultivos; todo se compararía en validación.
- **Estabilidad.** Repetir el entrenamiento con dos o tres semillas mostraría cuánto varían las cifras entre corridas; la diferencia con la CNN (2,5 puntos de F1) es mucho mayor que la variación esperable.
- **Despliegue.** El modelo `.keras` incluye la ampliación y la normalización, así que recibe directamente el parche RGB de 64 × 64. Se registrará en MLflow con su configuración, mapa de clases y métricas de validación y prueba.

## Referencias

- [Reporte de línea base y selección de características](baseline_models.md).
- [Datos y preprocesamiento](../data/data_definition.md).
- Tan, M. y Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML.
- [Transferencia de aprendizaje y ajuste fino en Keras](https://keras.io/guides/transfer_learning/).
