# Despliegue del modelo

El modelo final (EfficientNetB0 ajustada a EuroSAT, 96,35 % de exactitud en prueba) se expone como una **API REST** con FastAPI, empaquetada en un **contenedor Docker** y registrada en **MLflow**. Cualquier cliente puede enviar una o varias imágenes y recibir la clase de uso del suelo con sus probabilidades. [Reporte del modelo](../modeling/model_report.md).

> **Alcance de esta entrega:** ejecución local con Docker. El contenedor queda preparado para llevarlo a una plataforma compatible si se decide publicarlo más adelante (sección [Plataforma](#plataforma-de-despliegue)).

## Infraestructura

### Nombre del modelo

- **Modelo registrado en MLflow:** `eurosat-landuse-clasificador`, versión 1, alias `produccion`.
- **Archivo:** `transferencia_efficientnetb0.keras` (38 MB, 4,06 millones de parámetros).
- **Servicio:** `eurosat-api` (imagen Docker).

### Diagrama de arquitectura

```mermaid
flowchart LR
    subgraph Cliente
        U[Usuario o sistema<br/>curl, Python, /docs]
    end
    subgraph Contenedor["Contenedor eurosat-api (1 vCPU, 1 GiB)"]
        A[Uvicorn<br/>servidor ASGI] --> F[FastAPI<br/>validación, límites, clave]
        F --> P[Predictor<br/>grafo TensorFlow compilado]
        P --> M[(transferencia_efficientnetb0.keras<br/>+ class_mapping.json)]
    end
    subgraph Entrenamiento["Entrenamiento (fuera de línea)"]
        T[scripts/training/transfer.py] --> E[scripts/evaluation/test.py]
        E --> R[(Registro MLflow<br/>eurosat-landuse-clasificador@produccion)]
    end
    U -- "HTTPS POST /predict (imágenes)" --> A
    A -- "JSON: clase, probabilidad, top-3" --> U
    R -. "versión aprobada se copia a la imagen" .-> M
    LB[Balanceador / plataforma<br/>réplicas 1..N] --- Contenedor
```

El servicio no guarda estado ni imágenes: cada petición se resuelve con el modelo en memoria. Por eso escala **horizontalmente**: la plataforma (o un balanceador) puede ejecutar N réplicas idénticas del contenedor y repartir el tráfico entre ellas.

### Plataforma de despliegue

El artefacto de despliegue es una imagen Docker, así que corre igual en cualquiera de estas plataformas:

| Opción | Uso | Escalado | Estado |
| --- | --- | --- | --- |
| **Local con Docker** | Desarrollo y demostración | Manual (`--scale` o varias réplicas) | Alcance de esta entrega |
| **Google Cloud Run** | Producción ligera, URL pública con HTTPS | Automático de 0 a N réplicas según el tráfico | Opción futura |
| **Hugging Face Spaces (Docker)** | Demostración pública gratuita | Una réplica, se suspende si no hay uso | Opción futura |

Para esta entrega, el servicio se presenta para ejecución local con Docker.

### Requisitos técnicos

| Componente | Versión o valor | Notas |
| --- | --- | --- |
| Python | 3.12 | Imagen base `python:3.12-slim` |
| TensorFlow / Keras | 2.22 / 3.16 | Las mismas versiones con que se entrenó el modelo |
| FastAPI / Uvicorn | ≥ 0.115 / ≥ 0.30 | Servidor ASGI |
| Pillow, NumPy | Recientes | Lectura de imágenes |
| CPU | 1 vCPU por réplica | No requiere GPU para inferencia |
| Memoria | 1 GiB por réplica | Medido: ~620 MB con el modelo cargado |
| Disco | ~1,5 GB | Imagen Docker (estimado; la mayor parte es TensorFlow) |
| Red | Puerto 8000 (configurable con `PORT`) | |

Dependencias exactas de la imagen: [`deployment/requirements.txt`](../../deployment/requirements.txt). Se instala solo lo necesario para inferencia (no DVC, scikit-learn ni MLflow).

**Desempeño medido** (un proceso, CPU de 16 hilos, red local): mediana de **51 ms** por petición con una imagen y **148 ms** con 32 imágenes (≈ 4,6 ms por imagen); **17 peticiones/s** con 4 clientes simultáneos, sin errores. Arranque en frío: ~30 s, casi todo en cargar TensorFlow.

### Requisitos de seguridad

- **Autenticación:** si se define `EUROSAT_API_KEY`, `/predict` exige el encabezado `X-API-Key` con ese valor (comparación en tiempo constante). `/health` y `/info` quedan abiertos para los chequeos de la plataforma. En una exposición pública la clave es obligatoria.
- **Cifrado en tránsito:** HTTPS lo provee la plataforma (Cloud Run y Hugging Face lo incluyen) o un proxy inverso; el contenedor habla HTTP solo dentro de la red de la plataforma.
- **Validación de entrada:** máximo 32 imágenes por petición y 2 MB por imagen (configurables); archivos que no son imágenes se rechazan con 415, excesos con 400 y 413.
- **Privacidad:** las imágenes solo se procesan en memoria; no se guardan ni se registran.
- **Contenedor:** se ejecuta con un usuario sin privilegios (`uid 10001`) y contiene solo el código de la API y el modelo.
- **Secretos:** la clave se pasa como variable de entorno o gestor de secretos de la plataforma; nunca se escribe en el repositorio.

## Código de despliegue

### Archivo principal

[`src/eurosat_landuse/deployment/api.py`](../../src/eurosat_landuse/deployment/api.py): la aplicación FastAPI (`eurosat_landuse.deployment.api:app`). Carga el modelo una sola vez al arrancar.

| Ruta | Método | Descripción |
| --- | --- | --- |
| `/predict` | POST | Clasifica 1 a 32 imágenes (`multipart/form-data`, campo `files`). Todas pasan juntas por el modelo en una sola inferencia. |
| `/health` | GET | Estado del servicio y versión del modelo (para chequeos de la plataforma). |
| `/info` | GET | Clases, formato de entrada, límites y métricas de prueba del modelo. |
| `/docs` | GET | Documentación interactiva (Swagger) para probar la API desde el navegador. |

### Rutas de acceso a los archivos

| Archivo | Función |
| --- | --- |
| [`src/eurosat_landuse/deployment/api.py`](../../src/eurosat_landuse/deployment/api.py) | Rutas, validación, límites y clave de la API |
| [`src/eurosat_landuse/deployment/predictor.py`](../../src/eurosat_landuse/deployment/predictor.py) | Carga del modelo, preparación de imágenes y predicción por lotes (reutilizable sin FastAPI) |
| [`Dockerfile`](../../Dockerfile) y [`.dockerignore`](../../.dockerignore) | Imagen de la API |
| [`deployment/requirements.txt`](../../deployment/requirements.txt) | Dependencias de la imagen |
| [`scripts/deployment/register_mlflow.py`](../../scripts/deployment/register_mlflow.py) | Registro del modelo, métricas y reportes en MLflow |
| [`tests/test_api.py`](../../tests/test_api.py) | Pruebas automáticas de la API (incluye una con el modelo real) |
| `data/processed/transferencia_keras/` | Modelo, mapa de clases y métricas (versionado con DVC; ver abajo) |

### Variables de entorno

Ninguna es obligatoria en local.

| Variable | Valor por defecto | Descripción |
| --- | --- | --- |
| `EUROSAT_MODEL_PATH` | `data/processed/transferencia_keras/transferencia_efficientnetb0.keras` (en Docker: `/app/modelo/...`) | Ruta del modelo |
| `EUROSAT_CLASSES_PATH` | `class_mapping.json` junto al modelo | Mapa clase → índice |
| `EUROSAT_MODEL_VERSION` | `1` | Versión que reportan `/health` y `/predict` (debe coincidir con la de MLflow) |
| `EUROSAT_API_KEY` | (vacía: sin clave) | Clave exigida en `/predict` |
| `EUROSAT_MAX_FILES` | `32` | Imágenes máximas por petición |
| `EUROSAT_MAX_BYTES` | `2097152` (2 MB) | Tamaño máximo por imagen |
| `PORT` | `8000` | Puerto del contenedor |
| `WEB_CONCURRENCY` | `1` | Procesos de Uvicorn por contenedor (~620 MB cada uno) |
| `MLFLOW_TRACKING_URI` | `sqlite:///mlflow.db` | Registro de MLflow (solo para `register_mlflow.py`) |

### Origen del modelo

El modelo se versiona con **DVC en el mismo Google Drive que las imágenes**. Git guarda el puntero [`data/processed/transferencia_keras.dvc`](../../data/processed/transferencia_keras.dvc) y Drive guarda la carpeta `transferencia_keras/` (9 archivos, 39 MB): el modelo `.keras`, el mapa de clases, las métricas de validación y prueba, los informes y las figuras. Antes de construir la imagen o arrancar la API se recupera con la credencial del equipo ([flujo con DVC](../data/dvc_google_drive.md)):

```bash
dotenv run -- dvc pull data/processed/transferencia_keras.dvc
```

Una versión nueva del modelo se publica con `dvc add data/processed/transferencia_keras`, `dotenv run -- dvc push` y un commit del puntero, igual que las imágenes.

## Documentación del despliegue

### Instrucciones de instalación

Primero se recupera el modelo desde Drive (ver [Origen del modelo](#origen-del-modelo)): `dotenv run -- dvc pull data/processed/transferencia_keras.dvc`.

**Opción A: Docker (recomendada).** Desde la raíz del repositorio, con el modelo en `data/processed/transferencia_keras/`:

```bash
docker build -t eurosat-api:1 .
docker run -d --name eurosat-api -p 8000:8000 -e EUROSAT_API_KEY=<clave> eurosat-api:1
```

**Opción B: Python, sin Docker** (desarrollo):

```bash
python -m pip install -e ".[despliegue]"
uvicorn eurosat_landuse.deployment.api:app --host 0.0.0.0 --port 8000
```

**Verificación:** `curl http://localhost:8000/health` debe responder `{"estado":"ok", ...}` tras ~30 s de arranque, y `python -m pytest tests -q` debe pasar las 7 pruebas.

### Instrucciones de configuración

- **Clave de acceso:** definir `EUROSAT_API_KEY` en la plataforma (como secreto) antes de exponer la API.
- **Capacidad:** 1 vCPU y 1 GiB por réplica con `WEB_CONCURRENCY=1`. Para más tráfico, aumentar réplicas (escalado horizontal) en lugar de procesos por contenedor.
- **Chequeo de salud:** apuntar el de la plataforma a `/health`, con un periodo de gracia de 60 s para el arranque. El `Dockerfile` ya incluye un `HEALTHCHECK`.
- **Registro en MLflow:** `python scripts/deployment/register_mlflow.py` crea la corrida con parámetros, curvas, métricas de validación y prueba, reportes y el modelo, y le pone el alias `produccion`. Ver el tablero con `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

### Evidencia de MLflow

Se registró localmente la corrida `transferencia_efficientnetb0` en el experimento `eurosat-landuse`, con sus métricas de validación y prueba. El modelo `eurosat-landuse-clasificador` quedó registrado como versión 1 con el alias `produccion`.

![Corrida y métricas del experimento en MLflow](figures/mlflow_experimento.png)

![Versión 1 del modelo registrado en MLflow](figures/mlflow_modelo_registrado.png)

### Instrucciones de uso

Desde la terminal:

```bash
curl -X POST http://localhost:8000/predict \
  -H "X-API-Key: <clave>" \
  -F "files=@Highway_1.jpg" -F "files=@River_10.jpg"
```

Respuesta (resumida):

```json
{
  "n": 2, "milisegundos": 40.5, "version_modelo": "1",
  "resultados": [
    {"archivo": "Highway_1.jpg", "clase": "Highway", "probabilidad": 1.0,
     "top": [{"clase": "Highway", "probabilidad": 1.0}, "..."],
     "redimensionada": false, "tamano_original": [64, 64]}
  ]
}
```

Desde Python:

```python
import requests
with open("parche.jpg", "rb") as f:
    r = requests.post("http://localhost:8000/predict", files=[("files", f)], headers={"X-API-Key": "<clave>"})
print(r.json()["resultados"][0]["clase"])
```

También se puede usar desde el navegador en `http://localhost:8000/docs`.

**Entrada esperada:** parches RGB de 64 × 64 px de Sentinel-2 (unos 10 m por píxel). Imágenes de otro tamaño se redimensionan y la respuesta lo indica con `redimensionada: true`; a otra escala o con otro sensor la predicción es menos confiable. El modelo solo se evaluó con imágenes de Europa.

### Instrucciones de mantenimiento

**Monitoreo.**
- Disponibilidad con `/health` y alertas si falla.
- Latencia y errores HTTP en los registros de la plataforma: la respuesta incluye `milisegundos`. Referencia: < 100 ms por imagen.
- Calidad sin etiquetas: vigilar la distribución de clases predichas y la probabilidad media. Una caída de la confianza o un cambio fuerte de la distribución frente a la de EuroSAT indica imágenes distintas a las de entrenamiento (deriva).

**Actualizar el modelo.**
1. Reentrenar (`scripts/training/transfer.py`) y comparar en validación con el modelo vigente.
2. Evaluar una vez en prueba (`scripts/evaluation/test.py`) y verificar las metas del charter.
3. Registrar en MLflow (`register_mlflow.py`), que crea una versión nueva y le mueve el alias `produccion`.
4. Construir la imagen con una etiqueta nueva (`eurosat-api:2`) y `EUROSAT_MODEL_VERSION=2`; desplegarla.
5. **Reversión:** volver a desplegar la etiqueta anterior de la imagen y devolver el alias a la versión previa.

**Cuándo reentrenar:** si hay deriva sostenida, si se incorporan imágenes nuevas etiquetadas (otras regiones o fechas) o si el *recall* de alguna clase en una muestra revisada cae por debajo de 0,90 (hoy `PermanentCrop` está en 0,8987).

**Dependencias:** actualizar TensorFlow, Keras y FastAPI en `deployment/requirements.txt` con cada versión del modelo y volver a correr las pruebas; revisar avisos de seguridad de la imagen base cada mes.

## Costos de la infraestructura

Estimación de referencia, a precios públicos aproximados; confirmar con la calculadora de cada proveedor antes de contratar.

| Escenario | Configuración | Costo mensual estimado |
| --- | --- | --- |
| Local / demostración | Docker en el equipo de un integrante | USD 0 |
| Hugging Face Spaces | CPU básica gratuita (2 vCPU, 16 GB); se suspende sin uso | USD 0 |
| Cloud Run, demo académica | 1 vCPU, 1 GiB, escala a 0; ~10.000 peticiones al mes | USD 0 (dentro del nivel gratuito) |
| Cloud Run, uso moderado | 1 réplica siempre activa (sin arranque en frío) | USD 30 a 60 |
| Máquina virtual pequeña | 2 vCPU, 2–4 GB, siempre encendida, con Docker | USD 15 a 35 |
| Registro de imágenes | ~1,5 GB en Artifact Registry o Docker Hub | USD 0 a 1 |

**Cálculo para Cloud Run:** a ~50 ms de CPU por petición, 10.000 peticiones suman unos 500 vCPU-segundos al mes, muy por debajo del nivel gratuito. El costo real lo marca mantener réplicas encendidas: con escala a 0 se paga solo el uso, pero la primera petición tras un periodo inactivo tarda ~30 s (arranque en frío).

**Mantenimiento (esfuerzo):** unas 2 horas al mes para revisar monitoreo, dependencias e imagen base, más 1 o 2 días por cada actualización del modelo (reentrenar en GPU de Colab, evaluar, registrar y desplegar). El reentrenamiento en Colab gratuito no tiene costo; en GPU de pago serían unos USD 5 a 10 por corrida.
