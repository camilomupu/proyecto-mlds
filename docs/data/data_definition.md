# Definición de los datos

## Origen de los datos

El conjunto de datos utilizado es **EuroSAT** (Helber et al., 2019), en su versión **RGB**. Contiene 27,000 imágenes satelitales tomadas por el satélite Sentinel-2 sobre distintas zonas de Europa, etiquetadas en 10 clases de uso del suelo.

Los datos se obtienen de forma pública desde el repositorio oficial en Zenodo (`https://zenodo.org/record/7711810`, archivo `EuroSAT_RGB.zip`), con respaldo en Hugging Face Hub (`blanchon/EuroSAT_RGB`) en caso de que la descarga directa no esté disponible.

## Especificación de los scripts para la carga de datos

- `src/eurosat_landuse/database/loaders.py` y `scripts/data_acquisition/main.py`: versión en script de la misma carga (Zenodo y, como alternativa, el alojamiento del DFKI; valida el conteo por clase y guarda `data/raw/eurosat_metadata.csv`). Las imágenes que no se pueden abrir o no son de 64x64x3 no detienen la carga: se tratan en la fase 2.
- `scripts/data_acquisition/carga_datos.ipynb`: notebook principal de carga (listo para ejecutar en Google Colab). Verifica si el dataset ya existe localmente en `data/raw/EuroSAT_RGB`; si no, descarga `EuroSAT_RGB.zip` desde Zenodo (o usa Hugging Face Hub como respaldo), descomprime los archivos, verifica el conteo por clase y dimensiones (`64x64` RGB) y muestra ejemplos de cada clase.

## Referencias a rutas o bases de datos origen y destino

### Rutas de origen de datos

- **Ubicación de los archivos de origen:** descarga directa desde Zenodo (`EuroSAT_RGB.zip`, ~94.7 MB) y almacenamiento local en `data/raw/EuroSAT_RGB/`.
- **Estructura de los archivos:** directorio raíz con 10 subcarpetas, una por cada clase de uso del suelo (`AnnualCrop`, `Forest`, `HerbaceousVegetation`, `Highway`, `Industrial`, `Pasture`, `PermanentCrop`, `Residential`, `River`, `SeaLake`). Cada subcarpeta contiene imágenes en formato `.jpg` de 64x64 píxeles en modo RGB.
- **Transformación y limpieza en esta etapa:** durante la carga no se alteran las imágenes originales; solo se comprueba la cantidad de archivos por carpeta y una muestra de dimensiones/canales. La normalización de píxeles, la partición estratificada (entrenamiento, validación y prueba) y el aumento de datos se realizarán en la siguiente fase (`scripts/preprocessing/main.py`).

### Base de datos de destino

- Este proyecto no utiliza una base de datos relacional ni un almacén de destino externo. Los datos se conservan en el sistema de archivos local (`data/raw/` para los datos crudos y `data/processed/` para las particiones preparadas en la siguiente fase), gestionados con `DVC` para garantizar la reproducibilidad.

## Preprocesamiento y análisis exploratorio (fase 2)

### Código

- [`src/eurosat_landuse/preprocessing/`](../../src/eurosat_landuse/preprocessing/)
  - `images.py`: `read_image`, `to_float01` (escala a [0, 1]), `standardize` (por canal) y `augment` (volteos y giros de 90°, que conservan la clase).
  - `features.py`: `image_features` calcula, por imagen, nueve características de color y contraste, el hash MD5 de los píxeles y si se pudo leer; `load_or_extract_features` guarda el resultado en caché (CSV).
  - `cleaning.py`: `clean_dataset` aplica la política de limpieza y devuelve el conteo de acciones.
  - `splits.py`: `stratified_split` (70/15/15 por clase, semilla 42) y `compute_channel_stats` (media y desviación por canal, solo con entrenamiento).
- [`src/eurosat_landuse/eda/`](../../src/eurosat_landuse/eda/): `analysis.py` (calidad, estadísticas por clase, ranking de variables, correlación, distancias entre clases, PCA) y `report.py` (genera el reporte en Markdown).
- [`src/eurosat_landuse/visualization/plots.py`](../../src/eurosat_landuse/visualization/plots.py): las diez figuras del reporte.
- [`scripts/eda/main.py`](../../scripts/eda/main.py): ejecuta el análisis y escribe `docs/data/data_summary.md` y `docs/data/figures/`.
- [`scripts/preprocessing/main.py`](../../scripts/preprocessing/main.py): limpia, parte los datos y guarda los archivos de `data/processed/`.

```bash
pip install -e .
python scripts/data_acquisition/main.py
python scripts/eda/main.py            # genera docs/data/data_summary.md y las figuras
python scripts/preprocessing/main.py  # genera data/processed/
```

### Política de limpieza

| Problema | Cómo se detecta | Decisión |
| --- | --- | --- |
| Imagen ilegible o de tamaño distinto de 64x64x3 | Error al abrirla o metadatos | Se elimina |
| Duplicado exacto con **etiquetas distintas** | Mismo hash MD5 de los píxeles, más de una clase | Se eliminan todas las copias (etiqueta ambigua) |
| Duplicado exacto con la **misma** etiqueta | Mismo hash, una sola clase | Se conserva la primera copia |
| Brillo atípico (regla 1,5·IQR) o imagen casi uniforme (contraste < 2) | Características de la imagen | Solo se reporta; no se elimina (puede ser un ejemplo válido) |

### Transformaciones para el modelado

1. Escalar los píxeles a [0, 1] (dividir por 255).
2. Estandarizar por canal con la media y la desviación **del conjunto de entrenamiento** (guardadas en `normalization_stats.json`), para no filtrar información de validación ni prueba.
3. Aumento de datos (volteo horizontal/vertical y giro de 90°) **solo en entrenamiento**.
4. Partición estratificada 70/15/15, semilla 42, guardada en `eurosat_clean_split.csv`.

La partición es aleatoria; parches vecinos pueden quedar en conjuntos distintos (fuga espacial), limitación ya anotada en el marco del proyecto.

### Archivos de salida (`data/processed/`, no se versionan en git)

| Archivo | Contenido |
| --- | --- |
| `eurosat_features.csv` | Metadatos + características de cada imagen, **sin limpiar** (caché) |
| `eurosat_clean_split.csv` | Tabla limpia con la columna `particion` (`train`, `val`, `test`) |
| `normalization_stats.json` | Media y desviación por canal (escala [0, 1]) del entrenamiento |
| `class_mapping.json` | Clase → entero (0 a 9) |

El resumen de los resultados está en el [reporte de datos](data_summary.md).
