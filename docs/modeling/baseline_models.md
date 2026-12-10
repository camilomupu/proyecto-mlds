# Reporte de línea base

Clasificamos parches RGB de EuroSAT de 64 × 64 píxeles en diez categorías de uso del suelo. La partición estratificada con semilla 42 contiene 18.900 imágenes de entrenamiento, 4.050 de validación y 4.050 de prueba.

## Descripción de los modelos

La regresión logística establece una referencia para medir qué aporta la CNN. Entrenamos la misma CNN con y sin aumento, y después añadimos *Batch Normalization* a la variante con mejor F1 macro de validación. Por último, comparamos todas con transferencia de aprendizaje desde una red preentrenada en ImageNet (EfficientNetB0), que el charter plantea como segundo enfoque.

## Variables de entrada

| Modelo | Entrada y configuración |
| --- | --- |
| Regresión logística | Estadísticas de color, brillo y contraste y descriptores HOG de textura y bordes. |
| CNN sin aumento | Píxeles normalizados con estadísticas de entrenamiento. |
| CNN con aumento | La misma arquitectura con giros de 90° y reflejos aleatorios durante el entrenamiento. |
| CNN con *Batch Normalization* | La mejor configuración de aumento por F1 macro, con una capa de normalización después de cada convolución. |
| Transferencia (EfficientNetB0) | Parche ampliado a 96 × 96 px, con el mismo aumento. EfficientNet aplica su propia normalización de ImageNet. |

El aumento cambia la orientación del parche y conserva su categoría. En validación usamos las imágenes originales con la misma normalización de píxeles.

## Selección y extracción de características

Usamos cuatro técnicas, de la más simple a la más elaborada:

| Técnica | Tipo | Qué hace | Por qué en este problema |
| --- | --- | --- | --- |
| Estadísticas de color (9 variables) | Extracción manual | Media y desviación por canal, brillo, contraste y exceso de verde | El EDA mostró que la dispersión de intensidades separa bien las clases (ANOVA F de `desv_b` = 7.163) |
| HOG (324 variables) | Extracción manual | Histograma de orientaciones de bordes en celdas de 16 × 16 px | Las clases con color parecido difieren en su forma: líneas de autopistas y ríos, parcelas de cultivos |
| ANOVA F (`SelectKBest`) | Selección por filtro | Conserva las k variables con mayor F | El EDA encontró variables muy redundantes (r = 0,99 entre `brillo` y `media_g`) |
| PCA | Extracción lineal | Proyecta en componentes no correlacionadas | Alternativa a la selección cuando la información está repartida entre muchas variables HOG |

Las CNN y la red preentrenada hacen además **extracción aprendida**: sus capas convolucionales aprenden los rasgos a partir de los píxeles (ver [reporte del modelo](model_report.md)).

Todas las técnicas se ajustan solo con entrenamiento dentro de un `Pipeline` (estandarización → selector → regresión logística) y se comparan con el F1 macro de validación. [Código](../../src/eurosat_landuse/preprocessing/selection.py) · [script](../../scripts/feature_selection/main.py).

| Variables de la regresión logística | N.º de variables | Exactitud | F1 macro | Tiempo de ajuste |
| --- | ---: | ---: | ---: | ---: |
| Solo color | 9 | 66,20 % | 0,6504 | 2 s |
| Solo HOG | 324 | 59,21 % | 0,5717 | 33 s |
| **Color + HOG (todas)** | **333** | **79,48 %** | **0,7879** | **328 s** |
| Color + HOG, ANOVA F con k = 250 | 250 | 79,33 % | 0,7859 | 8 s |
| Color + HOG, PCA al 99 % de varianza | 169 | 78,67 % | 0,7794 | 9 s |
| Color + HOG, ANOVA F con k = 100 | 100 | 75,21 % | 0,7430 | — |

Los resultados completos de cada k y cada fracción de varianza están en `data/processed/seleccion_caracteristicas/resultados.json`.

![F1 macro en validación por conjunto de variables y número de variables seleccionadas](figures/seleccion_caracteristicas.png)

**Lo que muestran los resultados:**

- **Color y HOG son complementarios.** Por separado no pasan de 0,65 de F1 macro; juntos llegan a 0,79. El color distingue el tipo de superficie y HOG su forma.
- **ANOVA confirma el EDA.** Las 9 variables de color ocupan los 9 primeros puestos del ranking (encabezado por `desv_b`), y con k = 250 se conservan todas junto con 241 de las 324 variables HOG.
- **Seleccionar no mejora el F1, pero sí la eficiencia.** Con k = 250 el F1 baja solo 0,002 y el ajuste pasa de 328 s a 8 s; PCA al 99 % usa la mitad de las variables con una pérdida de 0,009. La regresión logística ya está regularizada (L2), así que la redundancia no la perjudica tanto como para que filtrar variables la mejore.
- **Decisión:** la línea base de regresión logística usa las 333 variables, porque es la de mayor F1. Si el modelo de referencia tuviera que reentrenarse a menudo, ANOVA con k = 250 sería la opción, con un costo mínimo en F1.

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
| **Transferencia (EfficientNetB0)** | **Sí** | **15** | **19** | **96,00 %** | **0,9586** | **90,13 %** |

La transferencia se entrenó en dos etapas: 5 épocas solo de la capa de salida con la base congelada, y luego ajuste fino de las últimas 60 capas de la base (20 con pesos) con una tasa de aprendizaje diez veces menor (0,0001). Guardó la época 15, la décima del ajuste fino, y la parada temprana la detuvo en la 19. Se entrenó en CPU (31 minutos); las CNN se entrenaron en otra máquina, por lo que los tiempos no son comparables, aunque sí lo son la partición, el aumento y el criterio de selección. [Código](../../src/eurosat_landuse/training/transfer.py) · [script](../../scripts/training/transfer.py).

![Curvas de la transferencia: la etapa de ajuste fino empieza en la época 6](figures/curvas_aprendizaje_transferencia.png)

Las CNN simples llegaron al límite de 30 épocas y guardaron los pesos de las épocas 25 y 26. En la variante con *Batch Normalization*, la parada temprana se activó en la época 22, seis épocas después de su mejor F1 macro.

![Pérdida, exactitud y F1 macro por época. Las líneas punteadas indican los modelos guardados.](figures/curvas_aprendizaje.png)

## Análisis de los resultados

La CNN con aumento clasificó correctamente 3.791 de las 4.050 imágenes, 196 más que la CNN sin aumento. En su mejor época, la brecha entre entrenamiento y validación fue de 1,14 puntos porcentuales, frente a 10,06 puntos en la variante sin aumento. Las curvas sugieren que los giros y reflejos redujeron el sobreajuste en esta corrida. Añadir *Batch Normalization* a la variante con aumento dejó la exactitud en 90,99 % y el F1 macro en 0,9075.

![Matriz de confusión de la CNN con aumento, en conteos y porcentajes por clase real](figures/matriz_confusion_cnn_con_aumento.png)

El error más frecuente fue clasificar 32 imágenes de `HerbaceousVegetation` como `PermanentCrop`. En el sentido inverso hubo 20 errores. Las clases con *recall* inferior a 0,90 fueron `Highway` (87,47 %), `HerbaceousVegetation` (88,22 %) y `River` (89,87 %).

## Conclusiones

- **Frente a la referencia:** todas las redes superan a la regresión logística (79,46 %). La mejor CNN propia llega a 93,60 % y la transferencia a 96,00 %, la única que pasa el 95 % del charter en validación.
- **Qué aporta la transferencia:** los rasgos aprendidos en ImageNet sirven para EuroSAT. Con la base congelada (solo la capa de salida entrenada) ya obtiene 92,3 % en 5 épocas, casi lo mismo que la mejor CNN tras 26; el ajuste fino suma 3,7 puntos. Además, es la única con *recall* de al menos 0,90 en todas las clases en validación.
- **Sobreajuste:** en la época guardada la brecha entre entrenamiento y validación es de 3,1 puntos (99,10 % frente a 96,00 %), mayor que la de la CNN con aumento (1,14), y la pérdida de validación deja de bajar desde la época 11. La parada temprana por F1 macro evita seguir entrenando en esa zona.
- **Selección:** la transferencia tiene el mayor F1 macro de validación, el criterio fijado de antemano, y se elige como modelo final. Su evaluación en prueba está en el [reporte del modelo](model_report.md). [Criterios del proyecto](../business_understanding/project_charter.md).

## Referencias

- [Definición y preprocesamiento de EuroSAT](../data/data_definition.md).
- [Parada temprana en Keras](https://keras.io/api/callbacks/early_stopping/).
- [Comandos para reproducir el entrenamiento y el informe](../../README.md#-modelamiento-fase-3).
