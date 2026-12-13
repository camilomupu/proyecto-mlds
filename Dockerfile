# API del clasificador EuroSAT. Construir desde la raíz del repositorio, con el modelo ya en
# data/processed/transferencia_keras/ (dotenv run -- dvc pull data/processed/transferencia_keras.dvc):
#
#   docker build -t eurosat-api:1 .
#   docker run -p 8000:8000 eurosat-api:1
#
# Ver docs/deployment/deploymentdoc.md.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    PYTHONPATH=/app/src \
    EUROSAT_MODEL_PATH=/app/modelo/transferencia_efficientnetb0.keras \
    EUROSAT_MODEL_VERSION=1 \
    PORT=8000 \
    WEB_CONCURRENCY=1

WORKDIR /app
COPY deployment/requirements.txt deployment/requirements.txt
RUN pip install -r deployment/requirements.txt

# Solo el código que usa la API y el modelo con su mapa de clases y métricas de prueba.
COPY src/eurosat_landuse/__init__.py src/eurosat_landuse/__init__.py
COPY src/eurosat_landuse/deployment src/eurosat_landuse/deployment
COPY data/processed/transferencia_keras/transferencia_efficientnetb0.keras \
     data/processed/transferencia_keras/class_mapping.json \
     data/processed/transferencia_keras/metricas_prueba.json \
     modelo/

# Usuario sin privilegios.
RUN useradd --create-home --uid 10001 api && chown -R api /app
USER api

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)"

# WEB_CONCURRENCY procesos por contenedor; para escalar más, se replican contenedores.
CMD ["sh", "-c", "uvicorn eurosat_landuse.deployment.api:app --host 0.0.0.0 --port ${PORT} --workers ${WEB_CONCURRENCY}"]
