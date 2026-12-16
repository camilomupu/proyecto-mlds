# Informe de salida

## Resumen Ejecutivo

Este informe cierra el proyecto de clasificación de uso del suelo con imágenes satelitales Sentinel-2 (EuroSAT RGB, parches de 64 × 64 píxeles, 10 clases). Seguimos las cinco fases de TDSP y entregamos un clasificador que **supera dos de las tres metas del *project charter*** en el conjunto de prueba, una API REST en Docker que lo sirve y la documentación de cada fase.

El modelo final es una **EfficientNetB0 preentrenada en ImageNet y ajustada a EuroSAT**. Se eligió por tener el mayor F1 macro en validación entre los cinco modelos comparados y se evaluó una sola vez en las 4.050 imágenes de prueba:

| Criterio del charter | Meta | Prueba | ¿Cumple? |
| --- | ---: | ---: | :---: |
| Exactitud | 95 % | **96,35 %** | Sí |
| F1 macro | 0,95 | **0,9620** | Sí |
| *Recall* mínimo por clase | 0,90 | **0,8987** (`PermanentCrop`) | No, por una imagen |

El *recall* de `PermanentCrop` fue 337/375; con 338 aciertos habría llegado a 0,90. Los autores del conjunto reportan 98,57 % con redes más profundas, así que nuestro resultado queda por debajo de esa referencia, pero por encima de la meta propuesta.

## Resultados del proyecto

### Entregables por fase

| Fase | Entregables | Dónde están |
| --- | --- | --- |
| 1. Entendimiento del negocio y carga de datos | *Project charter*, código de carga con validación del conteo por clase, definición y diccionario de datos | [Charter](../business_understanding/project_charter.md), [definición](../data/data_definition.md), [diccionario](../data/data_dictionary.md) |
| 2. Preprocesamiento y análisis exploratorio | Limpieza, características por imagen, partición estratificada 70/15/15 (semilla 42), normalización con estadísticas de entrenamiento, reporte con 10 figuras | [Resumen de los datos](../data/data_summary.md) |
| 3. Modelamiento | Regresión logística, tres variantes de CNN y transferencia de aprendizaje; selección de características (ANOVA F, PCA, HOG); evaluación en validación y en prueba | [Línea base](../modeling/baseline_models.md), [reporte del modelo](../modeling/model_report.md) |
| 4. Despliegue | API REST (FastAPI) en un contenedor Docker, modelo registrado en MLflow, modelo versionado con DVC, pruebas automáticas | [Documentación del despliegue](../deployment/deploymentdoc.md) |
| 5. Evaluación y entrega final | Evaluación en prueba (`scripts/evaluation/test.py`), este informe y el video de presentación | Este documento |

### Calidad de los datos

El análisis exploratorio no encontró imágenes ilegibles, de otro tamaño ni duplicadas, así que la limpieza no eliminó nada (27.000 imágenes). Sí encontró 2.052 imágenes casi uniformes, casi todas de `SeaLake` (1.933), que se conservaron por ser escenas homogéneas válidas. Las variables que mejor separaban las clases eran de dispersión (la desviación del canal azul y el contraste), lo que anticipó que la textura importaría más que el color medio.

### Evaluación del modelo final y comparación con el modelo base

Todos los modelos se compararon con la misma partición, el mismo aumento y el mismo criterio de selección (F1 macro en validación). La prueba solo la vio el modelo elegido:

| Modelo | Exactitud (val.) | F1 macro (val.) | *Recall* mínimo (val.) |
| --- | ---: | ---: | ---: |
| Regresión logística (color + HOG), línea base | 79,46 % | 0,7877 | 57,07 % |
| CNN sin aumento | 88,77 % | 0,8837 | 75,20 % |
| CNN con aumento | 93,60 % | 0,9340 | 87,47 % |
| CNN con *Batch Normalization* | 90,99 % | 0,9075 | 79,47 % |
| **Transferencia (EfficientNetB0)** | **96,00 %** | **0,9586** | **90,13 %** |

El modelo final mejora 16,5 puntos de exactitud a la línea base y 2,4 a la mejor CNN propia. Todos superan con holgura el modelo trivial (11,1 %). En prueba obtuvo 96,35 % de exactitud, algo mejor que en validación, lo que indica que la selección por validación no sobreestimó el desempeño.

![Matriz de confusión en prueba](../modeling/figures/matriz_confusion_prueba_transferencia.png)

### Interpretación de los errores

Los cuatro errores más frecuentes coinciden con los pares de clases que el análisis exploratorio señaló como parecidos:

- `PermanentCrop` ↔ `AnnualCrop` (14 y 10 errores): cultivos con textura de parcelas similar.
- `PermanentCrop` → `HerbaceousVegetation` (13): vegetación con textura parecida.
- `River` → `Highway` (14): ambos son elementos lineales que cruzan el parche.

`PermanentCrop` concentra el problema: 38 de sus 375 imágenes se clasifican mal, repartidas entre otras dos clases de vegetación.

### Relevancia para el negocio

Un clasificador con 96 % de exactitud permite dar una primera clasificación automática de parches de territorio que un analista revisa, en lugar de empezar de cero. Esto responde al problema planteado en el charter: los mapas de uso del suelo se desactualizan porque clasificar imágenes a mano es lento y costoso. El servicio responde en unos 51 ms por imagen (mediana, en CPU), de modo que un lote de 32 imágenes se clasifica en unos 150 ms.

## Lecciones aprendidas

### Desafíos encontrados

- **Un `.gitignore` demasiado amplio.** La línea `data/` ignoraba también `docs/data/`, así que las figuras del reporte no se subieron al repositorio en el primer intento. Se corrigió con `/data/`, que ignora solo la carpeta de la raíz.
- **El *recall* de una clase queda justo bajo la meta.** `PermanentCrop` quedó en 0,8987 frente a 0,90; con una imagen más acertada habría cumplido. Una meta por clase sobre 375 imágenes es muy sensible a pocos errores.
- **Cómputo limitado.** El presupuesto era Colab y GitHub, y la transferencia se entrenó en CPU (31 minutos), por lo que no pudimos explorar muchas configuraciones.
- **Fuga espacial.** La partición es aleatoria sobre parches que pueden ser vecinos, así que la exactitud en prueba podría ser algo mayor que la que se obtendría en zonas nuevas.

### Datos

- Validar el conteo por clase al cargar y calcular un resumen de calidad antes de limpiar evitó suposiciones: el conjunto resultó limpio, y la decisión de conservar las imágenes casi uniformes se basó en medirlas.
- Versionar las imágenes y el modelo con DVC en Google Drive permitió que los tres integrantes trabajaran con los mismos datos sin subirlos a git.
- Calcular la normalización solo con la partición de entrenamiento evitó filtrar información de validación y prueba.

### Modelamiento

- El aumento con giros de 90° y reflejos fue lo que más ayudó a la CNN: redujo la brecha entre entrenamiento y validación de 10,06 a 1,14 puntos, y subió la exactitud de 88,77 % a 93,60 %.
- Añadir *Batch Normalization* no mejoró la CNN en esta corrida (90,99 %). No todo lo que suele ayudar ayuda en cada problema; hay que medirlo.
- La transferencia de aprendizaje aportó más que todas las variantes de la CNN: con la base congelada ya alcanzó 92,3 % en 5 épocas, y el ajuste fino sumó 3,7 puntos.
- Reservar la prueba y evaluarla una sola vez (el script se niega a repetirla) evita convertirla en otra validación.

### Despliegue

- Empaquetar el servicio en una imagen Docker lo hace independiente de la plataforma; el modelo incluye la ampliación y la normalización, por lo que el cliente solo envía el parche.
- El servicio no guarda estado ni imágenes, lo que permite escalarlo con réplicas.

### Recomendaciones para futuros proyectos

- Separar la partición por zona geográfica (o por escena) para medir el desempeño en terreno nuevo.
- Repetir el entrenamiento con dos o tres semillas para conocer la variación entre corridas.
- Fijar con el equipo, desde el charter, qué se hace si una meta por clase queda cerca del umbral.
- Revisar los patrones de `.gitignore` antes del primer commit de cada carpeta nueva.

## Impacto del proyecto

### Impacto esperado

El proyecto es una demostración académica y no se opera en producción, así que no se midió un impacto en el negocio. Lo que sí deja es un flujo reproducible, desde los datos hasta un servicio que clasifica parches, con el que una entidad de planeación, agricultura o ambiente podría probar la clasificación automática como apoyo a la revisión de imágenes, comparando la misma zona en distintas fechas.

### Áreas de mejora y oportunidades

- **Subir el *recall* de `PermanentCrop`:** ampliar la entrada a 128 px, ajustar más capas de la base, ponderar esa clase en la pérdida o ajustar el umbral entre los cultivos; todo se compararía en validación.
- **Generalización:** el modelo solo se entrenó y evaluó con imágenes de Europa, de un solo sensor y a una escala fija. Antes de usarlo en otra región habría que validarlo allí.
- **Bandas adicionales:** la versión multiespectral de Sentinel-2 (13 bandas) podría separar mejor los cultivos.
- **Monitoreo en uso:** vigilar la distribución de clases predichas y la confianza media para detectar deriva, y definir un criterio de reentrenamiento.
- **Publicación:** elegir y configurar la plataforma pública donde se aloje el contenedor (Cloud Run o Hugging Face Spaces, según la documentación del despliegue).

## Conclusiones

- Cumplimos el objetivo del charter: un clasificador de uso del suelo documentado, versionado y desplegable. Superó la meta de exactitud (96,35 %) y de F1 macro (0,9620) en un conjunto de prueba reservado; el *recall* mínimo por clase quedó en 0,8987 frente a la meta de 0,90.
- La transferencia de aprendizaje desde ImageNet fue la decisión de mayor efecto sobre el resultado, seguida del aumento de datos.
- Los errores restantes se concentran en clases visualmente parecidas (cultivos y vegetación, ríos y autopistas), tal como anticipó el análisis exploratorio.
- Para un próximo proyecto recomendamos evaluar con una partición por zona geográfica y repetir los entrenamientos con varias semillas, para saber cuánto del resultado es robusto.

## Agradecimientos

- Al equipo de trabajo: Daniel Camilo Muñoz Puentes, Daniel Felipe Pacheco Monroy y César Felipe Pineda Ortiz, por compartir la responsabilidad de todas las fases.
- Al profesor y a los asistentes docentes del curso, por la guía y la retroalimentación durante las entregas semanales.
- A los autores del conjunto EuroSAT (Helber et al., 2019) y a Zenodo, por publicar los datos con licencia abierta.
- El proyecto no tuvo patrocinadores ni financiación: se realizó con herramientas gratuitas (GitHub, Google Colab y Google Drive).
