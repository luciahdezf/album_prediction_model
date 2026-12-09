# Pre-release · XGBoost y MLP frente a CatBoost (corrida del 7-12-2026)

Etiquetas brutas de noviembre (escuchas del panel Music4All-Onion/Last.fm), corte 14-06-2017, mismas variables, ventanas y regla de madurez que `pre_release_catboost_model.py`. Sin correcciones del bloque A (reediciones, panel débil 2005-2009), como pediste.

## 1. Verificaciones (ejecutadas)
| Comprobación | Noviembre | Esta corrida |
|---|---|---|
| Corte | 2017-06-14 | 2017-06-14 |
| Entrenamiento / test a 30 d | 9.565 / 5.566 | 9.565 / 5.566 |
| IDs y escuchas observadas de test a 30 d | — | 5.566 de 5.566 iguales a `predicciones_baseline_pre_release.csv`, 0 diferencias |
| MAE mediana global / por artista | 136,10 / 120,47 | 136,10 / 120,47 |
| CatBoost reproducido (todas las variantes y horizontes) | 114,33 a 30 d | diferencia máxima de MAE < 1e-6 |
| CatBoost fila a fila | — | 11.580 filas legibles de 1 d de `predicciones_catboost_pre_release.csv`: diferencia máx. 7e-15 |
| Historial del artista recalculado solo con ventanas cerradas en la fecha de cada canción | — | 0 discrepancias en los 5 horizontes |
| MBID compartidos entre entrenamiento y validación/test | — | 0 en todos los folds |

Nota: `predicciones_catboost_pre_release.csv` (13 MB) supera el límite de descarga del conector (10 MB); por eso el contraste fila a fila solo cubre la parte de 1 día. El notebook de comparativa lo hace completo si encuentra el archivo en Drive.

## 2. Resultados de test (ejecutados) · MAE en escuchas del panel
| Horizonte | Med. global | Med. artista | CatBoost | XGBoost | MLP |
|---|---|---|---|---|---|
| 1 d | 15,69 | 14,03 | **12,64** | 12,73 | 12,76 |
| 7 d | 66,56 | 58,89 | **54,76** | 55,47 | 58,30 |
| 30 d | 136,10 | 120,47 | **114,33** | 118,84 | 115,24 |
| 180 d | 295,78 | 291,14 | **270,59** | 296,91 | 303,77 |
| 365 d | **406,41** | 421,55 | 415,30 | 465,93 | 464,99 |
(artista + canción + calendario; el resto de variantes está en `metricas_comparativa_pre_release.csv`)

## 3. Archivos
### Código (`modelling/pre_release/…`)
- `comun/pre_release_comun.py` — **entra** `processed_data/features_pre_release.csv` y CSV de noviembre. **Hace** raíz configurable, corte, particiones de test y de los 3 bloques (copiadas de CatBoost), controles de fuga, medianas, métricas con/sin historial, tablas comparativas, bootstrap pareado y gráficos. **Sale** nada por sí solo.
- `xgboost/pre_release_xgboost_model.py` + `pre_release_xgboost_model.ipynb` (ejecutado) — búsqueda 2 prof. × 2 tasas × 200/400 árboles, objetivo `reg:absoluteerror`, categóricas nativas con categorías fijadas en el entrenamiento del fold, ausentes nativos.
- `mlp/pre_release_mlp_model.py` + `pre_release_mlp_model.ipynb` (ejecutado) — 64→32 vs 128→64, ReLU, dropout 0,1, AdamW (1e-3, wd 1e-4), pérdida L1, parada temprana en el bloque de validación, épocas finales = mediana de las mejores épocas de los 3 bloques.
- `comparativa/pre_release_comparativa_modelos.ipynb` (ejecutado) — lee los CSV, reproduce CatBoost para comparar canción a canción, tablas, gráficos, tramos temporales del test y bootstrap.

### Resultados (`modelled_data/`)
- `particiones_cv_`, `detalle_cv_`, `resumen_cv_`, `mejores_parametros_`, `particiones_`, `metricas_`, `predicciones_` + `xgboost_pre_release.csv` / `mlp_pre_release.csv`: mismo formato que los de CatBoost.
- `curvas_validacion_mlp_pre_release.csv`: MAE por época, fold y arquitectura.
- `metricas_comparativa_pre_release.csv`: **CSV para la vista «Resultados de modelos»** (horizonte, modelo, canciones, MAE, % de mejora frente a la mediana global, MAE con/sin historial).
- `mae_por_bloque_test_pre_release.csv`, `diferencias_bootstrap_pre_release.csv`, `cv_por_bloque_comparativa_pre_release.csv`.
- `predicciones_xgboost_pre_release.csv` y `predicciones_mlp_pre_release.csv` (campos de la app: id, artist, song, fecha_lanzamiento, horizonte_dias, modelo, con_historial_escuchas, escuchas_observadas, escuchas_previstas; solo filas de los modelos nuevos; nombres `xgboost_ambos|artista|cancion`, `mlp_ambos|artista|cancion`).

### Modelos (`model/pre_release/xgboost|mlp/`)
- XGBoost: `pre_release_xgboost_<conjunto>_<h>d_d<prof>_lr<tasa>_n<árboles>.json` + `_preprocesado.joblib`.
- MLP: `pre_release_mlp_<conjunto>_<h>d_<arquitectura>_e<épocas>.pt` (state_dict, capas, escala del objetivo, campos) + `_preprocesado.joblib` (ColumnTransformer de scikit-learn).
