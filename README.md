# 🛰️ Clasificación de Uso del Suelo con Imágenes Satelitales (EuroSAT)

Proyecto académico del curso **Metodologías Ágiles para el Desarrollo de Proyectos de Machine Learning** (Universidad Nacional de Colombia), desarrollado bajo el marco **TDSP (Team Data Science Process)**.

## 🎯 Objetivo

Desarrollar, documentar y desplegar un modelo de visión por computador capaz de clasificar imágenes satelitales **Sentinel-2** (parches RGB de 64×64 píxeles) en **10 categorías de uso del suelo**:

`AnnualCrop` · `Forest` · `HerbaceousVegetation` · `Highway` · `Industrial` · `Pasture` · `PermanentCrop` · `Residential` · `River` · `SeaLake`

## 📊 Datos

- **Dataset:** [EuroSAT RGB](https://zenodo.org/record/7711810) (Helber et al., 2019)
- **Volumen:** 27,000 imágenes `.jpg` de 64×64×3 (entre 2,000 y 3,000 imágenes por clase)

## 🛠️ Stack y Reproducibilidad

- **Entorno y Cómputo:** Python · Google Colab (GPU)
- **Versionado:** Git guarda el código y el puntero de DVC para `data/raw/EuroSAT_RGB/`. Google Drive es el remoto del proyecto. [Flujo de datos](docs/data/dvc_google_drive.md).
- **Seguimiento de Experimentos:** `MLflow`

## 📁 Estructura del Proyecto

- `docs/` — Documentación TDSP por fase (`business_understanding/`, `data/`, `modeling/`, `deployment/`, `acceptance/`).
- `scripts/` — Notebooks y scripts ejecutables por etapa (`data_acquisition/`, `eda/`, `preprocessing/`, `training/`, `evaluation/`).
- `src/eurosat_landuse/` — Código fuente modular: `database/` (carga), `preprocessing/` (limpieza y partición), `eda/` (análisis), `visualization/` (figuras).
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

## 👥 Integrantes

- **Daniel Camilo Muñoz Puentes**
- **Daniel Felipe Pacheco Monroy**
- **César Felipe Pineda Ortiz**
