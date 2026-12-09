# Pulso Musical · app Dash con datos reales (DAVD) · rediseño del 9‑12‑2026

App de **Dash + Plotly** que compara, para cada canción, álbum y artista, las escuchas reales con las previsiones pre‑release y post‑release ya calculadas en el TFG. No reentrena ningún modelo: solo consulta predicciones guardadas.

**Unidad:** escuchas registradas en el panel Music4All‑Onion / LFM‑2b (Last.fm) [1][2], no streams comerciales. **Panel:** 14‑02‑2005 a 20‑03‑2020. **Corte entrenamiento/test:** 14‑06‑2017.

Este rediseño aplica las cinco pantallas aprobadas por Lucía el 9‑12‑2026 (PNG en `rediseno/` de la carpeta del proyecto). La versión anterior queda en `app_v1_anterior.py`.

## 1. Cómo abrirla

### Opción A · Colab (recomendada, sin usar el PC)
1. Abre **`abrir_pulso_musical.ipynb`** con Google Colab.
2. *Entorno de ejecución → Ejecutar todas.* Monta Drive, instala `requirements.txt`, pasa `verificar_app.py` y arranca la app dentro del notebook. Tarda 1‑2 minutos: los datos de `datos_app/` ya están preparados.
3. `pulso_musical_colab.ipynb` solo hace falta si hay que **regenerar** `datos_app/` desde la SQLite (5‑10 minutos).

### Opción B · Cualquier equipo con Python 3.10+
```bash
pip install -r requirements.txt
python app.py            # http://127.0.0.1:8050
python verificar_app.py
```
Si los datos están en otra carpeta, usa la variable de entorno `PULSO_DATOS`.

## 2. Las cinco pestañas

| Pestaña | Para qué sirve | Qué tiene |
|---|---|---|
| **Inicio** | Entender la app y empezar | Buscador grande, 3 pasos, 3 ejemplos reales (Finesse, Self Control, Natureza Caos), qué hay en cada pestaña y las 3 conclusiones clave, calculadas de `metricas.parquet`. |
| **Canción** | ¿Cuántas escuchas tendrá? | Selector de momento (botones rápidos, deslizador o clic en el gráfico) · 3 cifras clave · real frente a previsto · hitos · recuadro con el mejor modelo de antes y de después del estreno y su bloque · **Comparar otros modelos** (casillas, gráfico y tabla con el error en los hitos cerrados) · enlace a la vista por bloques. |
| **Álbum** | La suma de sus canciones | La misma estructura que Canción, más la tabla **Canciones del álbum** (escuchas, lo esperado, real/esperado, previsión a 1 año y peso en el álbum). «Ver →» abre la canción en el mismo día y con «← Volver al álbum». |
| **Artista** | Todo su catálogo | Selector de **hito** (las canciones salieron en fechas distintas y se comparan a la misma edad) · real frente a esperado por lanzamiento · dispersión canción a canción · tabla de lanzamientos con «Ver álbum →» · lista completa plegada. |
| **Modelos** | ¿Qué modelo acierta más? | Dos modos. **Todas las canciones de test:** mapa de calor de bloques × algoritmos, referencias con su IC 95 %, mejora por día de actualización y tabla de todos los hitos. **Una canción por bloques:** bloques 1‑5 (artista, artista + canción, canción, referencias y después del estreno) con gráfico y tabla de cada uno. |

Arriba hay un **buscador único** (canción, álbum o artista; no hace falta el nombre exacto) y el botón plegado **«Viendo el catálogo a …»** para reconstruir otra fecha.

## 3. Reglas que aplica la app

- **Día 1 = estreno.** El acumulado del día *d* suma los días 1..*d*; el día 0 es antes del estreno. Un hito *h* se cierra si *d ≥ h*. El **2.º año** son las escuchas de los días 366‑730.
- **Previsión antes del estreno por defecto = mejor modelo de test por hito** (`logica.MEJOR_PRE`, se calcula de `metricas.parquet`): CatBoost artista + canción en 1 día, 1 semana y 6 meses, CatBoost ajustado por exposición en 1 mes y 1 año, y la mediana global en el 2.º año (único modelo disponible). Si a una canción le falta esa previsión se usa CatBoost artista + canción y, si tampoco está, la mediana global. La app dice qué modelo usa.
- **Previsión actual** = la actualización post‑release del último corte *k ≤ d* (1, 7, 30, 180, 365), con el método **elegido en validación**, no en test, para no sobreajustar al test [9]. El total nunca baja de lo ya observado. La popularidad temprana predice la tardía [3][4], con regresión cuantílica [5].
- **Fecha del catálogo:** reconstrucción histórica. El día elegido no puede superar la edad de la canción en esa fecha, así que nunca se usa una escucha posterior.
- **Álbum:** suma las canciones del álbum que están en el panel y se estrenaron el mismo día que el álbum; las de otra fecha (singles previos) se listan aparte. Las previsiones solo suman canciones con previsión (test).
- **Artista:** cada canción entra en un hito solo si ese hito ya está cerrado en la fecha del catálogo y tiene cobertura.
- **Gráficos:** las previsiones pre‑release solo existen en 1, 7, 30, 180 y 365 días; las líneas discontinuas solo unen esos puntos. El día se cambia con `clickData` (traza invisible de captura) o con el deslizador; el estado va en `dcc.Store` [6][7]. La comparación de modelos por bloques usa varios gráficos pequeños con los mismos ejes (*small multiples*) [10].

## 4. Archivos

- **`app.py`** · layout y callbacks de las cinco pestañas. **`logica.py`** · reglas del rediseño (mejor modelo, hitos, álbum, artista, métricas) sin Dash. **`datos.py`** · carga de datos y acumulados exactos. **`assets/pulso.css`** · estilo aprobado en los PNG.
- **`verificar_app.py`** · 27 comprobaciones de extremo a extremo (salida en `verificacion_salida.txt`).
- **`preparar_datos_app.py`** y **`pulso_musical_colab.ipynb`** · regeneran `datos_app/` desde los archivos del TFG y la SQLite (sin cambios).
- **`datos_app/`** · `catalogo.parquet` (109.269 IDs), `predicciones.parquet` (5.670 canciones de test), `metricas.parquet` (162 filas), `series_diarias.parquet` (16.167 canciones, días 1‑730) y `resumen_datos.json`.

## 5. Comprobaciones (9‑12‑2026)
`verificar_app.py`: **27/27 correctas** con los datos completos de `datos_app/`. Entre otras:
- Finesse: día 6 = 438 y día 7 = 477; previsión a 1 año antes del estreno 1.773 (CatBoost + exposición) y 2.264 tras la actualización del día 7.
- iridescence (BROCKHAMPTON): día 30 = 8.719 = suma de sus 11 canciones; antes del estreno se esperaban 11.809 a 1 año; CASH queda aparte.
- BROCKHAMPTON: 50 canciones, 64.056 escuchas en su primer año, 35 de 36 por encima de lo esperado.
- MAE de la app = CSV de los experimentos; 80 filas recalculadas desde las predicciones (diferencia máxima 1,2·10⁻⁴).

Además se renderizaron sin errores 252 canciones × 4 días, 121 álbumes × 4 días, 82 artistas × 6 hitos y la pestaña Modelos en los 6 hitos, y se probó en Chrome (Playwright) la navegación completa, sin errores de consola.

## 6. Limitaciones
- Fechas originales de MusicBrainz, sin las correcciones del bloque B.
- La mediana por artista con predicción por canción es la versión de noviembre (7 y 30 d).
- Corrida post‑release provisional (8‑12‑2026); el 2.º año tiene un test corto (1.985 canciones).
- El buscador puede perder la primera letra si se escribe en el mismo instante en que se abre; basta con escribir tras hacer clic.

## Fuentes
[1] Moscati, M. et al. (2022). Music4All‑Onion. *CIKM ’22*. https://doi.org/10.1145/3511808.3557656
[2] Schedl, M. et al. (2022). LFM‑2b. *CHIIR ’22*. https://doi.org/10.1145/3498366.3505791
[3] Szabo, G. y Huberman, B. A. (2010). Predicting the popularity of online content. *Communications of the ACM*, 53(8), 80‑88. https://doi.org/10.1145/1787234.1787254
[4] Pinto, H., Almeida, J. M. y Gonçalves, M. A. (2013). Using early view patterns to predict the popularity of YouTube videos. *WSDM ’13*. https://doi.org/10.1145/2433396.2433443
[5] Koenker, R. y Bassett, G. (1978). Regression Quantiles. *Econometrica*, 46(1), 33‑50. https://doi.org/10.2307/1913643
[6] Plotly. Dash · Interactive Graphing (`clickData`). https://dash.plotly.com/interactive-graphing
[7] Plotly. Dash · Sharing Data Between Callbacks (`dcc.Store`). https://dash.plotly.com/sharing-data-between-callbacks
[8] Prokhorenkova, L. et al. (2018). CatBoost: unbiased boosting with categorical features. *NeurIPS*. https://arxiv.org/abs/1706.09516 · Chen, T. y Guestrin, C. (2016). XGBoost. *KDD ’16*. https://doi.org/10.1145/2939672.2939785
[9] Cawley, G. C. y Talbot, N. L. C. (2010). On over‑fitting in model selection and subsequent selection bias in performance evaluation. *JMLR*, 11, 2079‑2107.
[10] Tufte, E. R. (1983). *The Visual Display of Quantitative Information*. Graphics Press.
[11] Shneiderman, B. (1996). The eyes have it: a task by data type taxonomy for information visualizations. *IEEE Symposium on Visual Languages*. https://doi.org/10.1109/VL.1996.545307
