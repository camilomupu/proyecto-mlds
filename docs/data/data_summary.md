# Reporte de resumen de los datos

> Documento generado automáticamente por `scripts/eda/main.py` a partir de la ejecución sobre los datos reales.
> No editar a mano: volver a ejecutar el script. Semilla de muestreo y partición: 42.

## Resumen general de los datos

- **Imágenes totales:** 27.000 parches Sentinel-2 RGB; **clases:** 10.
- **Tamaño:** 64 × 64 píxeles, 3 canales (formato JPEG), unos 10 m por píxel.
- **Clase más grande:** AnnualCrop (3.000); **más pequeña:** Pasture (2.000); razón 1,50:1.
- **Tras la limpieza:** 27.000 imágenes (0 eliminadas).
- **Partición estratificada 70/15/15:** train 18.900, val 4.050, test 4.050.

![Distribución de clases](figures/class_distribution.png)

## Resumen de calidad de los datos

| Verificación | Resultado |
|---|---|
| Imágenes ilegibles | 0 |
| Tamaño distinto de 64×64×3 | 0 |
| Valores nulos en las características | 0 |
| Duplicados exactos, misma clase | 0 imágenes en 0 grupo(s) |
| Duplicados exactos, clases distintas (etiqueta ambigua) | 0 imágenes en 0 grupo(s) |
| Brillo atípico (fuera del intervalo de 9,4 a 176,8, regla 1,5·IQR) | 403 |
| Casi uniformes (contraste < 2) | 2.052 |

- Brillo atípico por clase: Industrial (116), AnnualCrop (113), Residential (70), PermanentCrop (49), Highway (47), HerbaceousVegetation (8).
- Imágenes casi uniformes por clase: SeaLake (1.933), Forest (119). Son el 64 % de SeaLake: más que un defecto, es un rasgo propio de esa clase (superficies homogéneas).
- **Valores faltantes:** una imagen ilegible no tendría características (quedarían en `NaN`); la política es eliminarla en lugar de imputar, porque no hay forma fiable de reconstruir sus píxeles. Se encontraron 0 casos.

**Acciones de limpieza aplicadas** (`src/eurosat_landuse/preprocessing/cleaning.py`):

| Acción | Imágenes |
|---|---|
| Eliminadas por ilegibles o tamaño distinto | 0 |
| Eliminadas por duplicado entre clases (todas las copias) | 0 |
| Eliminadas por duplicado de la misma clase (se conserva la primera) | 0 |
| Imágenes finales | 27.000 |

Las imágenes atípicas o casi uniformes **no se eliminan**: pueden ser ejemplos legítimos (p. ej. mar o lago muy homogéneo, nubes, sombras) y se mantienen para que el modelo vea esa variabilidad.

## Variable objetivo

La variable objetivo es `clase` (10 categorías de uso del suelo, multiclase y excluyente).

| clase | imagenes | porcentaje |
|---|---|---|
| AnnualCrop | 3.000 | 11,1 |
| Forest | 3.000 | 11,1 |
| HerbaceousVegetation | 3.000 | 11,1 |
| Residential | 3.000 | 11,1 |
| SeaLake | 3.000 | 11,1 |
| Highway | 2.500 | 9,3 |
| Industrial | 2.500 | 9,3 |
| PermanentCrop | 2.500 | 9,3 |
| River | 2.500 | 9,3 |
| Pasture | 2.000 | 7,4 |

- La razón entre la clase mayor y la menor es 1,50:1. El desbalance es moderado: se usará partición estratificada y se reportará macro-F1 además de la exactitud.

![Muestras por clase](figures/samples_per_class.png)

## Variables individuales

Se calcularon nueve características por imagen (ver `data_dictionary.md`). Medias por clase:

| clase | media_r | media_g | media_b | desv_r | desv_g | desv_b | brillo | contraste | exceso_verde |
|---|---|---|---|---|---|---|---|---|---|
| AnnualCrop | 129,60 | 120,02 | 117,17 | 39,27 | 20,72 | 16,30 | 122,56 | 25,34 | -6,72 |
| Forest | 39,36 | 64,46 | 75,96 | 4,22 | 4,15 | 2,81 | 58,26 | 3,83 | 13,59 |
| HerbaceousVegetation | 98,15 | 98,75 | 103,94 | 19,95 | 14,61 | 11,86 | 99,16 | 15,76 | -4,60 |
| Highway | 88,03 | 96,68 | 103,39 | 29,00 | 19,86 | 17,27 | 94,86 | 21,98 | 1,94 |
| Industrial | 123,38 | 125,41 | 134,35 | 46,94 | 40,13 | 37,68 | 125,82 | 41,65 | -6,91 |
| Pasture | 61,92 | 88,45 | 94,16 | 13,77 | 8,85 | 6,76 | 81,17 | 9,62 | 20,83 |
| PermanentCrop | 122,11 | 116,02 | 114,04 | 29,60 | 19,97 | 15,87 | 117,62 | 22,10 | -4,10 |
| Residential | 100,06 | 103,79 | 113,02 | 25,20 | 19,39 | 18,20 | 103,72 | 20,72 | -5,50 |
| River | 67,04 | 86,62 | 96,90 | 24,54 | 18,03 | 14,08 | 81,93 | 19,20 | 9,30 |
| SeaLake | 48,10 | 72,84 | 89,07 | 3,46 | 3,01 | 2,35 | 67,29 | 2,89 | 8,51 |

![Color medio por clase](figures/mean_color_per_class.png)

![Imagen promedio por clase](figures/mean_image_per_class.png)

![Brillo por clase](figures/brightness_boxplot.png)

![Histograma de intensidades](figures/pixel_histograms.png)

- Clase con menor brillo mediano: **Forest** (57,3); con mayor brillo mediano: **Industrial** (120,9).

**Normalización.** Estadísticas por canal calculadas solo con la partición de entrenamiento (18.900 imágenes, escala [0, 1]):

| Canal | Media | Desviación |
|---|---|---|
| R | 0,3439 | 0,2024 |
| G | 0,3800 | 0,1367 |
| B | 0,4075 | 0,1154 |

## Ranking de variables

Se midió cuánto separa cada característica a las clases con ANOVA (F) e información mutua:

| caracteristica | F | info_mutua | p_valor |
|---|---|---|---|
| desv_b | 7.163,4 | 0,819 | 0,0e+00 |
| contraste | 6.147,2 | 0,762 | 0,0e+00 |
| desv_g | 6.143,5 | 0,753 | 0,0e+00 |
| desv_r | 5.683,8 | 0,753 | 0,0e+00 |
| media_r | 3.323,1 | 0,609 | 0,0e+00 |
| brillo | 2.951,8 | 0,555 | 0,0e+00 |
| media_g | 2.613,4 | 0,515 | 0,0e+00 |
| media_b | 2.498,4 | 0,473 | 0,0e+00 |
| exceso_verde | 1.509,0 | 0,334 | 0,0e+00 |

![Ranking de características](figures/feature_ranking.png)

- La característica más discriminante según F es **desv_b** (F = 7.163,4); las tres primeras son: desv_b, contraste, desv_g.
- Estas características globales de color solo capturan una parte de la información: la textura y la forma (carreteras, ríos, parcelas) requieren un modelo sobre los píxeles.

## Relación entre variables explicativas

![Correlación entre características](figures/feature_correlation.png)

- El par más correlacionado es **brillo–media_g** (r = 0,99); por ello las características de color derivadas son redundantes entre sí y no conviene tratarlas como independientes.

![Similitud entre clases](figures/class_similarity.png)

- Pares de clases más parecidos (distancia entre centroides, menor = más parecidas): AnnualCrop–PermanentCrop (0,73); Forest–SeaLake (0,81); Highway–Residential (0,83). Se espera que sean las confusiones más frecuentes del modelo.

![PCA](figures/pca_scatter.png)

- Las dos primeras componentes explican 73 % y 3 % de la varianza de las miniaturas (76 % en total). Cuanto más se solapen las nubes de puntos, más difícil será separar esas clases con características lineales de color.

## Partición de los datos

| clase | train | val | test | total |
|---|---|---|---|---|
| AnnualCrop | 2.100 | 450 | 450 | 3.000 |
| Forest | 2.100 | 450 | 450 | 3.000 |
| HerbaceousVegetation | 2.100 | 450 | 450 | 3.000 |
| Highway | 1.750 | 375 | 375 | 2.500 |
| Industrial | 1.750 | 375 | 375 | 2.500 |
| Pasture | 1.400 | 300 | 300 | 2.000 |
| PermanentCrop | 1.750 | 375 | 375 | 2.500 |
| Residential | 2.100 | 450 | 450 | 3.000 |
| River | 1.750 | 375 | 375 | 2.500 |
| SeaLake | 2.100 | 450 | 450 | 3.000 |

## Conclusiones

1. **Calidad:** No se encontraron imágenes ilegibles, de tamaño incorrecto, con valores faltantes ni duplicadas; no fue necesario eliminar ninguna.
2. **Balance:** la razón entre la clase mayor y la menor es 1,50:1 (AnnualCrop frente a Pasture). Basta con partición estratificada y reportar macro-F1 junto con la exactitud; no hace falta remuestrear.
3. **Variables más informativas:** La **dispersión de intensidades** dentro de la imagen (desviaciones por canal y contraste; F medio 6.284) separa las clases mejor que el **color medio** (F medio 2.579): la variación interna de la escena importa más que su tono. La más discriminante es `desv_b`.
4. **Redundancia:** las características de color están muy correlacionadas entre sí (máximo r = 0,99, brillo–media_g); un modelo lineal sobre ellas debe usar pocas o regularizarse.
5. **Clases difíciles:** los pares más cercanos son AnnualCrop–PermanentCrop (0,73); Forest–SeaLake (0,81); Highway–Residential (0,83); se espera que concentren los errores del modelo y se revisarán en su matriz de confusión.
6. **Límite de las características globales:** las nueve características resumen color y contraste, pero no la forma ni la disposición espacial (carreteras, ríos, parcelas), y en el PCA las clases se solapan. Esto justifica un modelo convolucional sobre los píxeles normalizados con las estadísticas de entrenamiento.

## Reflexión y siguientes pasos

- **Fuga espacial:** la partición es aleatoria sobre parches que pueden ser vecinos geográficamente; la exactitud de prueba puede estar algo inflada. Se documenta como limitación.
- **Aumento de datos** (volteos y giros de 90°, `preprocessing.images.augment`) solo se aplicará al conjunto de entrenamiento.
- **Línea base** (fase de modelado): clasificador sobre las características de color y luego una CNN pequeña sobre los píxeles normalizados.
