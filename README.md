# 🛰️ Clasificación de Uso del Suelo con Imágenes Satelitales (EuroSAT)

Proyecto académico del curso **Metodologías Ágiles para el Desarrollo de Proyectos de Machine Learning** (Universidad Nacional de Colombia), desarrollado bajo el marco **TDSP (Team Data Science Process)**.

## 🎯 Objetivo

Desarrollar, documentar y desplegar un modelo de visión por computador capaz de clasificar imágenes satelitales **Sentinel-2** (parches RGB de 64×64 píxeles) en **10 categorías de uso del suelo**:

`AnnualCrop` · `Forest` · `HerbaceousVegetation` · `Highway` · `Industrial` · `Pasture` · `PermanentCrop` · `Residential` · `River` · `SeaLake`

## 📊 Datos

- **Dataset:** [EuroSAT RGB](https://zenodo.org/record/7711810) (Helber et al., 2019)
- **Volumen:** 27,000 imágenes `.jpg` de 64×64×3 (entre 2,000 y 3,000 imágenes por clase)

## 🛠️ Stack y Reproducibilidad

- **Entorno y cómputo:** Python, Keras con TensorFlow y Google Colab (GPU).
- **Versionado:** Git guarda el código y el puntero de DVC para `data/raw/EuroSAT_RGB/`. Google Drive es el remoto del proyecto. [Flujo de datos](docs/data/dvc_google_drive.md).
- **Seguimiento de Experimentos:** `MLflow`

## 📁 Estructura del Proyecto

- `docs/` — Documentación TDSP por fase (`business_understanding/`, `data/`, `modeling/`, `deployment/`, `acceptance/`).
- `scripts/` — Notebooks y scripts ejecutables por etapa (`data_acquisition/`, `eda/`, `preprocessing/`, `feature_selection/`, `training/`, `evaluation/`, `deployment/`).
- `src/eurosat_landuse/` — Código fuente modular: `database/` (carga), `preprocessing/` (limpieza, partición y selección de características), `eda/` (análisis), `models/` y `training/` (modelos), `evaluation/` (métricas), `visualization/` (figuras), `deployment/` (API).
- `tests/` — Pruebas automáticas de la API.
- `Dockerfile` y `deployment/` — Imagen y dependencias del servicio.
- `pyproject.toml` — Definición y dependencias del proyecto.

## ▶️ Cómo ejecutar (fases 1 y 2)

Desde la raíz, crea y activa un entorno virtual. En Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

```bash
python -m pip install -e .
python scripts/data_acquisition/main.py
python scripts/preprocessing/main.py
python scripts/eda/main.py
```

El script de adquisición usa las imágenes locales o descarga EuroSAT de Zenodo. Para recuperar la versión del equipo desde Drive, sigue el [flujo con DVC](docs/data/dvc_google_drive.md).

## 🧠 Modelamiento (fase 3)

Entrenamos una regresión logística y una CNN en Keras. Comparamos la CNN con y sin aumento de datos y probamos *Batch Normalization* en la variante con mayor F1 macro en validación. Cada CNN guarda el modelo de su mejor época.

El entrenamiento usa la GPU si TensorFlow la detecta y, en caso contrario, usa la CPU. Al iniciar, el script indica el dispositivo que está usando.

### Windows con CPU

Desde la raíz del repositorio, con el entorno virtual activo y los datos de la fase 2 listos, ejecuta estos comandos en PowerShell. TensorFlow entrena en CPU en este entorno.

```bash
python -m pip install -e .
python scripts/training/main.py
python scripts/evaluation/main.py
```

### Windows con GPU NVIDIA (WSL2)

**Abre Ubuntu.** En PowerShell, revisa `wsl -l -v`. Si falta Ubuntu, instálalo con `wsl --install -d Ubuntu` desde PowerShell como administrador. Si figura con versión 1, usa `wsl --set-version Ubuntu 2`. Entra con `wsl -d Ubuntu`. El controlador NVIDIA debe estar instalado en Windows. [Guía de WSL](https://learn.microsoft.com/es-es/windows/wsl/install).

**Ubica el repositorio.** En Ubuntu, `ls pyproject.toml` confirma que estás en la raíz. Si estás en otra carpeta, usa `cd` con la ruta de WSL. Por ejemplo, `D:\Proyectos\proyecto-mlds` corresponde a `cd '/mnt/d/Proyectos/proyecto-mlds'`.

**Instala y comprueba la GPU.** Si falta Python o `venv`, ejecuta `sudo apt update` y `sudo apt install python3 python3-venv`. Si el error de `ensurepip` pide un paquete específico, como `python3.14-venv`, instala ese paquete. Puedes activar un entorno de Ubuntu que ya tengas. La instalación usa una copia del código en Ubuntu para evitar problemas de permisos en `/mnt/`, y `TMPDIR` guarda los temporales de CUDA en disco. [Archivos en WSL](https://learn.microsoft.com/es-es/windows/wsl/filesystems).

```bash
python3 -m venv ~/.venvs/eurosat-keras  # Solo la primera vez.
source ~/.venvs/eurosat-keras/bin/activate
build_dir=$(mktemp -d "$HOME/eurosat-build.XXXXXX")
mkdir -p "$build_dir/src" "$HOME/.cache/eurosat-pip-tmp"
cp pyproject.toml README.md "$build_dir/"
cp -r src/eurosat_landuse "$build_dir/src/"
TMPDIR="$HOME/.cache/eurosat-pip-tmp" python -m pip install "${build_dir}[gpu]" &&
  python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

**Entrena y genera el informe.** Cuando la comprobación muestre una GPU, ejecuta estos comandos desde la raíz del repositorio. [TensorFlow en WSL2](https://www.tensorflow.org/install/pip#windows-wsl2).

```bash
python scripts/training/main.py
python scripts/evaluation/main.py
```

Si necesitas preparar los datos, ejecuta `python scripts/preprocessing/main.py` antes de entrenar.

### En Colab

Selecciona **GPU** en **Entorno de ejecución → Cambiar tipo de entorno de ejecución**. Ejecuta estas líneas desde la raíz del repositorio.

```python
%pip install -e .
!python scripts/preprocessing/main.py
!python scripts/training/main.py
!python scripts/evaluation/main.py
```

El preprocesamiento usa las imágenes disponibles en `data/raw/` o descarga EuroSAT de Zenodo. Para usar la versión del equipo, recupera primero las imágenes con [DVC en Colab](docs/data/dvc_google_drive.md#colab).

### Resultados

En `data/processed/modelamiento_keras/` quedan los modelos `.keras`, el mapa de clases, `metricas_validacion.json` y una muestra de las transformaciones de aumento. El script de evaluación genera `informe_validacion.md`, las curvas de aprendizaje, las matrices de confusión y los diagramas con las dimensiones de cada capa de las CNN guardadas. En Colab, descarga o copia la carpeta a Drive antes de cerrar la sesión.

`--epochs` fija el máximo de 30 épocas por defecto y `--patience` permite cambiar las 6 épocas sin mejora antes de parar. Para repetir el experimento y conservar ambas corridas, usa otra carpeta de salida.

```bash
python scripts/training/main.py --output-dir data/processed/modelamiento_keras_02
python scripts/evaluation/main.py --metrics data/processed/modelamiento_keras_02/metricas_validacion.json
```

El diseño y los resultados de los experimentos se describen en el [reporte de línea base](docs/modeling/baseline_models.md).

### Selección de características, transferencia de aprendizaje y prueba

```bash
python scripts/feature_selection/main.py   # compara color, HOG, ANOVA F y PCA con la regresión logística
python scripts/training/transfer.py        # EfficientNetB0 preentrenada: cabeza y luego ajuste fino
python scripts/evaluation/main.py --metrics data/processed/transferencia_keras/metricas_validacion.json
python scripts/evaluation/test.py --model data/processed/transferencia_keras/transferencia_efficientnetb0.keras --name "Transferencia (EfficientNetB0)"
```

`test.py` evalúa en la partición de prueba el modelo elegido con validación y se niega a repetir la evaluación si ya existe `metricas_prueba.json`. El modelo elegido y sus resultados están en el [reporte del modelo](docs/modeling/model_report.md).

## 🚀 Despliegue (fase 4)

El modelo final se sirve con una API REST (FastAPI) empaquetada en Docker y registrada en MLflow. El modelo está versionado con DVC: recupéralo con `dotenv run -- dvc pull data/processed/transferencia_keras.dvc` ([flujo con DVC](docs/data/dvc_google_drive.md)).

```bash
docker build -t eurosat-api:1 .
docker run -p 8000:8000 eurosat-api:1          # documentación interactiva en http://localhost:8000/docs
curl -F "files=@data/raw/EuroSAT_RGB/Forest/Forest_1.jpg" http://localhost:8000/predict
```

Sin Docker: `python -m pip install -e ".[despliegue]"` y `uvicorn eurosat_landuse.deployment.api:app --port 8000`. Pruebas: `python -m pytest tests -q`. Registro en MLflow: `python scripts/deployment/register_mlflow.py`.

Arquitectura, configuración, seguridad, mantenimiento y costos: [documentación del despliegue](docs/deployment/deploymentdoc.md).

## 👥 Integrantes

- **Daniel Camilo Muñoz Puentes**
- **Daniel Felipe Pacheco Monroy**
- **César Felipe Pineda Ortiz**
