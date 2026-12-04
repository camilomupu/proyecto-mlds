# Versionado de EuroSAT

DVC versiona `data/raw/EuroSAT_RGB/`. Git guarda el puntero `data/raw/EuroSAT_RGB.dvc` y Google Drive guarda las imágenes.

## Local

Con el [entorno del proyecto](../../README.md) activo, guarda el JSON OAuth que te entrega el responsable en una sola línea en `.env`, en la raíz del repositorio. Git ignora `.env` y `.dvc/credentials.json`.

```dotenv
GDRIVE_CREDENTIALS_DATA='<JSON OAuth completo>'
```

`dotenv run --` lee `.env` y pasa `GDRIVE_CREDENTIALS_DATA` al comando que aparece después de `--`. DVC usa esa variable para conectarse a Drive.

```bash
git pull
dotenv run -- dvc pull
```

## Colab

Desde la raíz de una copia actualizada del repositorio, guarda el mismo JSON OAuth en **Secrets** como `GDRIVE_CREDENTIALS_DATA` y habilita el acceso para el notebook.

La celda lee el secreto y lo pone en `os.environ` para que `dvc pull` reciba la misma variable que en local.

```python
%pip install -e .
import os
from google.colab import userdata

os.environ["GDRIVE_CREDENTIALS_DATA"] = userdata.get("GDRIVE_CREDENTIALS_DATA")
!dvc pull
```

## Publicación

Cuando cambien las imágenes, el responsable registra la versión y la sube a Drive:

```bash
dvc add data/raw/EuroSAT_RGB
dotenv run -- dvc push
```

Después publica el puntero actualizado en Git. En el primer envío incluye también la configuración del remoto.
