# Diccionario de datos

## Conjunto de datos: EuroSAT (RGB)

Cada observación corresponde a un parche de imagen satelital Sentinel-2 almacenado en disco y organizado por carpeta según su etiqueta de uso del suelo.

| Variable | Descripción | Tipo de dato | Rango/Valores posibles | Fuente de datos |
| --- | --- | --- | --- | --- |
| `image_path` | Ruta del archivo de imagen `.jpg` dentro de la carpeta de su clase | `string` | `data/raw/EuroSAT_RGB/<clase>/<archivo>.jpg` | EuroSAT RGB (Zenodo) |
| `image_rgb` | Matriz de píxeles de la imagen a color (alto × ancho × canales) | `uint8` (array `64x64x3`) | `0` a `255` por canal (R, G, B) | Sentinel-2 / EuroSAT RGB |
| `width` | Ancho de la imagen en píxeles | `int` | `64` | Metadatos de imagen |
| `height` | Alto de la imagen en píxeles | `int` | `64` | Metadatos de imagen |
| `channels` | Número de canales de color | `int` | `3` (RGB) | Metadatos de imagen |
| `label` | Clase de uso del suelo (variable objetivo, definida por el nombre de la subcarpeta) | `string` / categórica | 10 clases (ver tabla siguiente) | EuroSAT RGB (Zenodo) |

## Clases de la variable objetivo (`label`)

| Clase | Descripción | Cantidad |
| --- | --- | --- |
| `AnnualCrop` | Cultivos anuales | 3,000 |
| `Forest` | Zonas boscosas | 3,000 |
| `HerbaceousVegetation` | Vegetación herbácea | 3,000 |
| `Highway` | Autopistas y vías principales | 2,500 |
| `Industrial` | Zonas industriales | 2,500 |
| `Pasture` | Pastizales | 2,000 |
| `PermanentCrop` | Cultivos permanentes | 2,500 |
| `Residential` | Zonas residenciales | 3,000 |
| `River` | Ríos y cauces de agua | 2,500 |
| `SeaLake` | Mares y lagos | 3,000 |

## Nombres de columnas en las tablas generadas por el código

Las tablas que producen los scripts usan nombres en español. Equivalencias con la tabla anterior:

| Tabla anterior | Columna en los CSV |
| --- | --- |
| `image_path` | `ruta` (relativa a `data/raw/EuroSAT_RGB/`) |
| `width` / `height` / `channels` | `ancho` / `alto` / `canales` |
| `label` | `clase` |

## Tabla de características (`data/processed/eurosat_features.csv`)

Generada por `scripts/preprocessing/main.py` (el EDA la lee, no la recalcula). Tiene una fila por imagen (27.000 antes de limpiar) y las 5 columnas de metadatos más las siguientes. Los píxeles están en escala 0-255.

| Variable | Descripción | Tipo de dato | Rango/Valores posibles | Fuente de datos |
| --- | --- | --- | --- | --- |
| media_r, media_g, media_b | Intensidad media de cada canal en la imagen | Real (`float`) | 0 a 255 | Calculada de los píxeles |
| desv_r, desv_g, desv_b | Desviación estándar de cada canal en la imagen | Real (`float`) | 0 a 127.5 | Calculada de los píxeles |
| brillo | Luminancia media: 0.299 R + 0.587 G + 0.114 B | Real (`float`) | 0 a 255 | Calculada de los píxeles |
| contraste | Desviación estándar de la luminancia (textura global) | Real (`float`) | 0 a 127.5 | Calculada de los píxeles |
| exceso_verde | 2·media_g − media_r − media_b (índice de verdor; alto en vegetación) | Real (`float`) | −510 a 510 | Calculada de los píxeles |
| hash_pixeles | Huella MD5 de los píxeles; sirve para detectar duplicados exactos | Texto (`str`) | 32 caracteres hexadecimales; vacío si la imagen no se pudo leer | Calculada de los píxeles |
| legible | Indica si la imagen se pudo abrir | Booleano (`bool`) | `True` / `False` | Calculada al leer |

Si una imagen no se puede leer, sus características numéricas quedan vacías (`NaN`) y `legible` es `False`.

## Tabla limpia con partición (`data/processed/eurosat_clean_split.csv`)

Es la tabla anterior sin las imágenes eliminadas por la limpieza, más una columna:

| Variable | Descripción | Tipo de dato | Rango/Valores posibles | Fuente de datos |
| --- | --- | --- | --- | --- |
| particion | Conjunto al que pertenece la imagen (estratificado por clase, semilla 42) | Categórica (`str`) | `train` (70 %), `val` (15 %), `test` (15 %) | Generada por `stratified_split` |

## Otros archivos de salida

- `cleaning_actions.json`: `imagenes_iniciales`, `eliminadas_ilegibles_o_tamano`, `eliminadas_duplicados_entre_clases`, `eliminadas_duplicados_misma_clase` e `imagenes_finales`.
- `normalization_stats.json`: `mean` y `std` por canal (R, G, B), escala [0, 1], más `n_imagenes` usadas (solo entrenamiento).
- `class_mapping.json`: asignación de cada clase a un entero de 0 a 9 (orden alfabético de las clases).
