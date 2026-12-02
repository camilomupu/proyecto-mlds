# Definición de los datos

## Origen de los datos

El conjunto de datos utilizado es **EuroSAT** (Helber et al., 2019), en su versión **RGB**. Contiene 27,000 imágenes satelitales tomadas por el satélite Sentinel-2 sobre distintas zonas de Europa, etiquetadas en 10 clases de uso del suelo.

Los datos se obtienen de forma pública desde el repositorio oficial en Zenodo (`https://zenodo.org/record/7711810`, archivo `EuroSAT_RGB.zip`). Si Zenodo no responde, cada forma de carga tiene un respaldo distinto (ver abajo).

## Especificación de los scripts para la carga de datos

| Forma de carga | Fuente principal | Respaldo | Qué valida |
| --- | --- | --- | --- |
| `scripts/data_acquisition/main.py` (usa `src/eurosat_landuse/database/loaders.py`) | Zenodo | Alojamiento original del DFKI (`madm.dfki.de`) | Conteo exacto por clase; guarda `data/raw/eurosat_metadata.csv` |
| `scripts/data_acquisition/carga_datos.ipynb` (Google Colab) | Zenodo | Hugging Face Hub (`blanchon/EuroSAT_RGB`) | Conteo por clase y dimensiones; muestra ejemplos de cada clase |

Ambas formas verifican primero si el conjunto ya existe en `data/raw/` y solo descargan si hace falta. Las imágenes que no se pueden abrir o no son de 64x64x3 no detienen la carga: se registran y se tratan en el preprocesamiento.

## Referencias a rutas o bases de datos origen y destino

### Rutas de origen de datos

- **Ubicación de los archivos de origen:** descarga directa desde Zenodo (`EuroSAT_RGB.zip`, ~94.7 MB) y almacenamiento local en `data/raw/EuroSAT_RGB/`.
- **Estructura de los archivos:** directorio raíz con 10 subcarpetas, una por cada clase de uso del suelo (`AnnualCrop`, `Forest`, `HerbaceousVegetation`, `Highway`, `Industrial`, `Pasture`, `PermanentCrop`, `Residential`, `River`, `SeaLake`). Cada subcarpeta contiene imágenes en formato `.jpg` de 64x64 píxeles en modo RGB.
- **Transformación en la carga:** la carga no altera las imágenes originales; solo comprueba la cantidad de archivos por carpeta y las dimensiones/canales. La limpieza, la partición y la normalización se hacen después, en `scripts/preprocessing/main.py` (sección siguiente).

### Base de datos de destino

- Este proyecto no utiliza una base de datos relacional ni un almacén de destino externo. Los datos se conservan en el sistema de archivos local: `data/raw/` (imágenes crudas) y `data/processed/` (tablas de características, partición y estadísticas).
- **Versionado de los datos:** la carpeta `data/` no se sube a git (está en `.gitignore`) y por ahora **no se usa DVC**. La reproducibilidad se garantiza de otra forma: la fuente es pública y fija (registro de Zenodo 7711810), el script de carga valida el conteo exacto por clase, y todo lo que hay en `data/processed/` se regenera de forma determinista (semilla 42) ejecutando los scripts. DVC queda previsto en el marco del proyecto para cuando haya datos derivados costosos de regenerar (p. ej. modelos entrenados).

## Preprocesamiento y análisis exploratorio (fase 2)

### Código

- [`src/eurosat_landuse/preprocessing/`](../../src/eurosat_landuse/preprocessing/)
  - `images.py`: `read_image`, `to_float01` (escala a [0, 1]), `standardize` (por canal) y `augment` (volteos y giros de 90°, que conservan la clase).
  - `features.py`: `image_features` calcula, por imagen, nueve características de color y contraste, el hash MD5 de los píxeles y si se pudo leer; `load_or_extract_features` guarda el resultado en caché (CSV).
  - `cleaning.py`: `flag_problems` marca los problemas de cada imagen (inválida, duplicado entre clases o de la misma clase); es la única definición de esas reglas y la usan tanto la limpieza como el EDA. `clean_dataset` aplica la política y devuelve el conteo de acciones.
  - `splits.py`: `stratified_split` (70/15/15 por clase, semilla 42) y `compute_channel_stats` (media y desviación por canal, solo con entrenamiento, calculadas a partir de las características por imagen sin volver a leer los píxeles).
- [`src/eurosat_landuse/eda/`](../../src/eurosat_landuse/eda/): `analysis.py` (calidad, estadísticas por clase, ranking de variables, correlación, distancias entre clases, PCA) y `report.py` (genera el reporte en Markdown, con conclusiones).
- [`src/eurosat_landuse/visualization/plots.py`](../../src/eurosat_landuse/visualization/plots.py): las diez figuras del reporte.
- [`scripts/preprocessing/main.py`](../../scripts/preprocessing/main.py): extrae las características, limpia, parte los datos y guarda los archivos de `data/processed/`.
- [`scripts/eda/main.py`](../../scripts/eda/main.py): lee las salidas del preprocesamiento (no lo repite), ejecuta el análisis y escribe `docs/data/data_summary.md` y `docs/data/figures/`.

```bash
pip install -e .
python scripts/data_acquisition/main.py
python scripts/preprocessing/main.py  # genera data/processed/
python scripts/eda/main.py            # genera docs/data/data_summary.md y las figuras
```

### Política de limpieza

| Problema | Cómo se detecta | Decisión |
| --- | --- | --- |
| Valores faltantes: imagen ilegible (sin características, `NaN`) | Error al abrirla (`legible = False`) | Se elimina; no se imputa porque no hay forma fiable de reconstruir los píxeles |
| Tamaño distinto de 64x64x3 | Metadatos de la imagen | Se elimina |
| Duplicado exacto con **etiquetas distintas** | Mismo hash MD5 de los píxeles, más de una clase | Se eliminan todas las copias (etiqueta ambigua) |
| Duplicado exacto con la **misma** etiqueta | Mismo hash, una sola clase | Se conserva la primera copia |
| Brillo atípico (regla 1,5·IQR) o imagen casi uniforme (contraste < 2) | Características de la imagen | Solo se reporta; no se elimina (puede ser un ejemplo válido: la mayoría de las casi uniformes son mar o lago) |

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
| `cleaning_actions.json` | Cuántas imágenes eliminó cada regla de limpieza |
| `normalization_stats.json` | Media y desviación por canal (escala [0, 1]) del entrenamiento |
| `class_mapping.json` | Clase → entero (0 a 9) |

El resumen de los resultados está en el [reporte de datos](data_summary.md).
