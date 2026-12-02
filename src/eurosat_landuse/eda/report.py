"""Genera docs/data/data_summary.md a partir de los resultados reales del análisis."""

from __future__ import annotations

import pandas as pd


def _tabla(df: pd.DataFrame, formato: str = "{:.2f}", indice: bool = True) -> str:
    d = df.reset_index() if indice else df
    cab = "| " + " | ".join(str(c) for c in d.columns) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    filas = []
    for _, r in d.iterrows():
        celdas = [formato.format(v) if isinstance(v, float) else str(v) for v in r]
        filas.append("| " + " | ".join(celdas) + " |")
    return "\n".join([cab, sep, *filas])


def _dict_txt(d: dict) -> str:
    return ", ".join(f"{k} ({v})" for k, v in d.items()) if d else "ninguna"


def render_summary(*, feats: pd.DataFrame, limpio: pd.DataFrame, q: dict, acciones: dict,
                   por_clase: pd.DataFrame, rank: pd.DataFrame, corr: pd.DataFrame,
                   dist: pd.DataFrame, pares: list, pca_var: list, split: pd.DataFrame,
                   stats: dict, figuras: dict) -> str:
    n = len(feats)
    # Orden estable: por cantidad descendente y, en empates, alfabético.
    conteo = feats["clase"].value_counts().sort_index().sort_values(ascending=False, kind="stable")
    mayor, menor = conteo.idxmax(), conteo.idxmin()
    razon = conteo.max() / conteo.min()
    vistas = limpio.groupby("clase")["brillo"].median()
    top = rank.iloc[0]
    top3 = ", ".join(rank["caracteristica"].head(3))
    pares_txt = "; ".join(f"{a}–{b} ({d:.2f})" for a, b, d in pares)
    corr_abs = corr.where(~(corr.index.to_numpy()[:, None] == corr.columns.to_numpy()[None, :]))
    max_par = corr_abs.abs().stack().sort_values(ascending=False)
    cp = max_par.index[0]
    sp = split.groupby(["particion", "clase"]).size().unstack(0)[["train", "val", "test"]]
    fig = figuras

    # Casi uniformes: qué fracción de su clase representan (indica si es rasgo de la clase o defecto).
    unif = q["uniformes_por_clase"]
    clase_unif = max(unif, key=unif.get) if unif else None
    pct_unif = 100 * unif[clase_unif] / conteo[clase_unif] if clase_unif else 0.0

    # Dispersión (desviaciones y contraste) frente a color medio (medias, brillo, exceso de verde).
    f_por_var = rank.set_index("caracteristica")["F"]
    disp = ["desv_r", "desv_g", "desv_b", "contraste"]
    f_disp = f_por_var[disp].mean()
    f_color = f_por_var.drop(disp).mean()
    if f_disp > f_color:
        concl_disp = (f"La **dispersión de intensidades** dentro de la imagen (desviaciones por canal y "
                      f"contraste; F medio {f_disp:,.0f}) separa las clases mejor que el **color medio** "
                      f"(F medio {f_color:,.0f}): la variación interna de la escena importa más que su tono.")
    else:
        concl_disp = (f"El **color medio** (F medio {f_color:,.0f}) separa las clases mejor que la "
                      f"**dispersión de intensidades** (F medio {f_disp:,.0f}).")
    n_elim = n - acciones["imagenes_finales"]
    concl_calidad = (
        "No se encontraron imágenes ilegibles, de tamaño incorrecto, con valores faltantes ni duplicadas; "
        "no fue necesario eliminar ninguna." if n_elim == 0 else
        f"La limpieza eliminó {n_elim:,} imágenes ({100 * n_elim / n:.2f} %) por ser ilegibles, de tamaño "
        "incorrecto o duplicadas."
    )

    return f"""# Reporte de resumen de los datos

> Documento generado automáticamente por `scripts/eda/main.py` a partir de la ejecución sobre los datos reales.
> No editar a mano: volver a ejecutar el script. Semilla de muestreo y partición: 42.

## Resumen general de los datos

- **Imágenes totales:** {n:,} parches Sentinel-2 RGB; **clases:** {conteo.size}.
- **Tamaño:** 64 × 64 píxeles, 3 canales (formato JPEG), unos 10 m por píxel.
- **Clase más grande:** {mayor} ({conteo.max():,}); **más pequeña:** {menor} ({conteo.min():,}); razón {razon:.2f}:1.
- **Tras la limpieza:** {acciones['imagenes_finales']:,} imágenes ({n - acciones['imagenes_finales']:,} eliminadas).
- **Partición estratificada 70/15/15:** train {int((split['particion']=='train').sum()):,}, val {int((split['particion']=='val').sum()):,}, test {int((split['particion']=='test').sum()):,}.

![Distribución de clases](figures/{fig['class_distribution']})

## Resumen de calidad de los datos

| Verificación | Resultado |
|---|---|
| Imágenes ilegibles | {q['ilegibles']} |
| Tamaño distinto de 64×64×3 | {q['tamano_distinto']} |
| Valores nulos en las características | {q['nulos_en_caracteristicas']} |
| Duplicados exactos, misma clase | {q['dup_misma_clase_imagenes']} imágenes en {q['dup_misma_clase_grupos']} grupo(s) |
| Duplicados exactos, clases distintas (etiqueta ambigua) | {q['dup_entre_clases_imagenes']} imágenes en {q['dup_entre_clases_grupos']} grupo(s) |
| Brillo atípico (fuera de [{q['brillo_limites'][0]:.1f}, {q['brillo_limites'][1]:.1f}], regla 1,5·IQR) | {q['brillo_atipicas']} |
| Casi uniformes (contraste < 2) | {q['uniformes']} |

- Brillo atípico por clase: {_dict_txt(q['brillo_atipicas_por_clase'])}.
- Imágenes casi uniformes por clase: {_dict_txt(q['uniformes_por_clase'])}.{f" Son el {pct_unif:.0f} % de {clase_unif}: más que un defecto, es un rasgo propio de esa clase (superficies homogéneas)." if clase_unif and pct_unif >= 20 else ""}
- **Valores faltantes:** una imagen ilegible no tendría características (quedarían en `NaN`); la política es eliminarla en lugar de imputar, porque no hay forma fiable de reconstruir sus píxeles. Se encontraron {q['ilegibles']} casos.

**Acciones de limpieza aplicadas** (`src/eurosat_landuse/preprocessing/cleaning.py`):

| Acción | Imágenes |
|---|---|
| Eliminadas por ilegibles o tamaño distinto | {acciones['eliminadas_ilegibles_o_tamano']} |
| Eliminadas por duplicado entre clases (todas las copias) | {acciones['eliminadas_duplicados_entre_clases']} |
| Eliminadas por duplicado de la misma clase (se conserva la primera) | {acciones['eliminadas_duplicados_misma_clase']} |
| Imágenes finales | {acciones['imagenes_finales']:,} |

Las imágenes atípicas o casi uniformes **no se eliminan**: pueden ser ejemplos legítimos (p. ej. mar o lago muy homogéneo, nubes, sombras) y se mantienen para que el modelo vea esa variabilidad.

## Variable objetivo

La variable objetivo es `clase` (10 categorías de uso del suelo, multiclase y excluyente).

{_tabla(conteo.rename('imagenes').to_frame().assign(porcentaje=lambda d: (100*d['imagenes']/n).round(1)).rename_axis('clase'), formato='{:.1f}')}

- La razón entre la clase mayor y la menor es {razon:.2f}:1. {"El desbalance es moderado: se usará partición estratificada y se reportará macro-F1 además de la exactitud." if razon < 3 else "El desbalance es alto: habrá que ponderar clases o remuestrear."}

![Muestras por clase](figures/{fig['samples_per_class']})

## Variables individuales

Se calcularon nueve características por imagen (ver `data_dictionary.md`). Medias por clase:

{_tabla(por_clase.round(2))}

![Color medio por clase](figures/{fig['mean_color_per_class']})

![Imagen promedio por clase](figures/{fig['mean_image_per_class']})

![Brillo por clase](figures/{fig['brightness_boxplot']})

![Histograma de intensidades](figures/{fig['pixel_histograms']})

- Clase con menor brillo mediano: **{vistas.idxmin()}** ({vistas.min():.1f}); con mayor brillo mediano: **{vistas.idxmax()}** ({vistas.max():.1f}).

**Normalización.** Estadísticas por canal calculadas solo con la partición de entrenamiento ({stats['n_imagenes']:,} imágenes, escala [0, 1]):

| Canal | Media | Desviación |
|---|---|---|
| R | {stats['mean'][0]:.4f} | {stats['std'][0]:.4f} |
| G | {stats['mean'][1]:.4f} | {stats['std'][1]:.4f} |
| B | {stats['mean'][2]:.4f} | {stats['std'][2]:.4f} |

## Ranking de variables

Se midió cuánto separa cada característica a las clases con ANOVA (F) e información mutua:

{_tabla(rank[['caracteristica','F','info_mutua','p_valor']].assign(F=lambda d: d['F'].round(1), info_mutua=lambda d: d['info_mutua'].round(3), p_valor=lambda d: d['p_valor'].map(lambda v: f'{{v:.1e}}'.format(v=v))), formato='{}', indice=False)}

![Ranking de características](figures/{fig['feature_ranking']})

- La característica más discriminante según F es **{top['caracteristica']}** (F = {top['F']:.1f}); las tres primeras son: {top3}.
- Estas características globales de color solo capturan una parte de la información: la textura y la forma (carreteras, ríos, parcelas) requieren un modelo sobre los píxeles.

## Relación entre variables explicativas

![Correlación entre características](figures/{fig['feature_correlation']})

- El par más correlacionado es **{cp[0]}–{cp[1]}** (r = {corr.loc[cp[0], cp[1]]:.2f}); por ello las características de color derivadas son redundantes entre sí y no conviene tratarlas como independientes.

![Similitud entre clases](figures/{fig['class_similarity']})

- Pares de clases más parecidos (distancia entre centroides, menor = más parecidas): {pares_txt}. Se espera que sean las confusiones más frecuentes del modelo.

![PCA](figures/{fig['pca_scatter']})

- Las dos primeras componentes explican {pca_var[0]:.0%} y {pca_var[1]:.0%} de la varianza de las miniaturas ({sum(pca_var):.0%} en total). Cuanto más se solapen las nubes de puntos, más difícil será separar esas clases con características lineales de color.

## Partición de los datos

{_tabla(sp.assign(total=sp.sum(axis=1)).rename_axis('clase'), formato='{:.0f}')}

## Conclusiones

1. **Calidad:** {concl_calidad}
2. **Balance:** la razón entre la clase mayor y la menor es {razon:.2f}:1 ({mayor} frente a {menor}). Basta con partición estratificada y reportar macro-F1 junto con la exactitud; no hace falta remuestrear.
3. **Variables más informativas:** {concl_disp} La más discriminante es `{top['caracteristica']}`.
4. **Redundancia:** las características de color están muy correlacionadas entre sí (máximo r = {corr.loc[cp[0], cp[1]]:.2f}, {cp[0]}–{cp[1]}); un modelo lineal sobre ellas debe usar pocas o regularizarse.
5. **Clases difíciles:** los pares más cercanos son {pares_txt}; se espera que concentren los errores del modelo y se revisarán en su matriz de confusión.
6. **Límite de las características globales:** las nueve características resumen color y contraste, pero no la forma ni la disposición espacial (carreteras, ríos, parcelas), y en el PCA las clases se solapan. Esto justifica un modelo convolucional sobre los píxeles normalizados con las estadísticas de entrenamiento.

## Reflexión y siguientes pasos

- **Fuga espacial:** la partición es aleatoria sobre parches que pueden ser vecinos geográficamente; la exactitud de prueba puede estar algo inflada. Se documenta como limitación.
- **Aumento de datos** (volteos y giros de 90°, `preprocessing.images.augment`) solo se aplicará al conjunto de entrenamiento.
- **Línea base** (fase de modelado): clasificador sobre las características de color y luego una CNN pequeña sobre los píxeles normalizados.
"""
