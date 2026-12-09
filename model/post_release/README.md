# Post-release · matriz completa de cortes y horizontes (Pulso Musical)

**CORRIDA PROVISIONAL · 8‑12‑2026 · fechas originales de MusicBrainz (sin las correcciones del bloque B).** Unidad: **escuchas registradas en el panel Music4All‑Onion/LFM‑2b (Last.fm)** [1][2], no streams comerciales. Amplía `E_referencia_provisional_2026-12-08/post_release_referencia.py` (los originales no se tocan).

## 1. Qué se ha ejecutado

**Convención.** El día 1 es el del estreno. El corte *k* se hace al cierre del día *k*, así que se han observado los días relativos 0..k−1, que son las ventanas guardadas `escuchas_{k}d`. Para un horizonte *h ≤ k* el total es **observado** si la ventana tiene cobertura. Para *h > k* se guardan por separado lo observado hasta el corte, las escuchas futuras previstas y el total previsto, que nunca baja de lo ya observado. Las etiquetas vacías (ventana sin cobertura) se mantienen vacías y los ceros se tratan como ceros registrados.

**Largo plazo (L)** = escuchas **adicionales del segundo año**, días relativos +365 a +729. Sale de `sql_segundo_anio` en `A3_recuento_independiente.csv`, el recuento SQL que el bloque A hizo directamente sobre `escuchas_diarias.sqlite` (`auditar_horizontes_sqlite.py`, ventana (365, 729)). Solo cuenta si la ventana está completa dentro del panel: el estreno es posterior al 14‑02‑2005 y estreno + 729 ≤ 20‑03‑2020. Da **11.759** canciones con segundo año completo, la misma cifra que `C1_cobertura_segundo_anio.csv` del bloque B para «con etiqueta 365d». No ha hecho falta descargar la SQLite de 2,8 GB.

### Combinaciones ejecutadas, tamaño de muestra y resultado en test (mismos IDs dentro de cada horizonte)

Corte histórico **14‑06‑2017**. Test = estrenos posteriores al corte con la etiqueta *h* observada. Δ = MAE del modelo − MAE de la referencia pre‑release (CatBoost artista + canción; en L, la mediana global). El IC 95 % es un **bootstrap emparejado por artista** (1.000 réplicas, semilla 42). «Mejora» o «empeora» significa que el IC no cruza 0; si lo cruza, es «inconcluyente». Para cada (corte, horizonte) se muestra el método elegido en validación temporal. El resto de métodos está en `metricas_por_corte_y_horizonte.csv`.

| h | Corte | Método | Canciones | MAE | Error medio con signo | Δ vs pre (IC 95 %) · veredicto | Δ vs pre ajustado por exposición |
|---|---:|---|---:|---:|---:|---|---|
| 1 | 0 | pre_mediana_global | 5568 | 15,7 | -14,6 | 3,0 (2,5 a 3,6) · empeora |  |
| 1 | 0 | **pre_catboost_ambos** | 5568 | 12,6 | -8,0 | referencia |  |
| 7 | 0 | pre_mediana_global | 5568 | 66,6 | -58,0 | 11,8 (9,2 a 14,4) · empeora |  |
| 7 | 0 | **pre_catboost_ambos** | 5568 | 54,8 | -23,6 | referencia |  |
| 7 | 1 | cohorte_todo | 5568 | 25,0 | -3,6 | -29,8 (-34,0 a -25,9) · mejora |  |
| 30 | 0 | pre_mediana_global | 5566 | 136,1 | -107,6 | 21,8 (15,4 a 28,6) · empeora | 25,7 · empeora |
| 30 | 0 | **pre_catboost_ambos** | 5566 | 114,3 | -27,4 | referencia | 4,0 · empeora |
| 30 | 0 | pre_catboost_exposicion | 5566 | 110,4 | -48,9 | -4,0 (-6,0 a -1,9) · mejora |  |
| 30 | 1 | cohorte_todo | 5566 | 103,9 | 45,0 | -10,4 (-16,6 a -3,8) · mejora | -6,4 · mejora |
| 30 | 7 | qr_restante_reciente | 5566 | 36,1 | 4,5 | -78,3 (-86,5 a -70,9) · mejora | -74,3 · mejora |
| 180 | 0 | pre_mediana_global | 5557 | 295,8 | -183,2 | 25,2 (12,7 a 39,7) · empeora |  |
| 180 | 0 | **pre_catboost_ambos** | 5557 | 270,6 | -22,7 | referencia |  |
| 180 | 1 | qr_restante_reciente | 5557 | 220,0 | 26,4 | -50,6 (-65,0 a -36,2) · mejora |  |
| 180 | 7 | qr_tray_reciente | 5557 | 148,0 | -16,5 | -122,6 (-136,0 a -109,6) · mejora |  |
| 180 | 30 | qr_tray_reciente | 5557 | 97,5 | -30,3 | -173,1 (-187,7 a -158,9) · mejora |  |
| 365 | 0 | pre_mediana_global | 5469 | 406,4 | -182,0 | -8,9 (-28,7 a 10,8) · inconcluyente | 41,1 · empeora |
| 365 | 0 | **pre_catboost_ambos** | 5469 | 415,3 | 63,8 | referencia | 50,0 · empeora |
| 365 | 0 | pre_catboost_exposicion | 5469 | 365,3 | -64,6 | -50,0 (-59,4 a -41,0) · mejora |  |
| 365 | 1 | qr_obs_reciente | 5469 | 360,1 | 108,1 | -55,2 (-73,9 a -35,7) · mejora | -5,2 · **inconcluyente** |
| 365 | 7 | qr_restante_reciente | 5469 | 248,7 | 11,8 | -166,6 (-184,2 a -149,7) · mejora | -116,6 · mejora |
| 365 | 30 | qr_restante_reciente | 5469 | 183,5 | -25,4 | -231,8 (-251,7 a -212,8) · mejora | -181,8 · mejora |
| 365 | 180 | qr_tray_reciente | 5469 | 62,5 | -10,4 | -352,8 (-372,4 a -330,2) · mejora | -302,8 · mejora |
| L | 0 | **pre_mediana_global** | 1985 | 199,1 | -1,6 | referencia |  |
| L | 30 | qr_obs_reciente | 1985 | 151,3 | -41,7 | -47,9 (-56,8 a -39,7) · mejora |  |
| L | 180 | qr_tray_reciente | 1985 | 123,7 | -51,2 | -75,4 (-83,9 a -67,0) · mejora |  |
| L | 365 | qr_tray_reciente | 1985 | 104,1 | -55,1 | -95,0 (-104,4 a -85,8) · mejora |  |

Medias observadas en test: 16,6 (1 d), 76,0 (7 d), 165,6 (30 d), 390,2 (180 d), 549,0 (365 d) y 246,6 (L). Hay 2.135–2.199 artistas por horizonte y 920 en L. El pre‑release ajustado por exposición del bloque D (`normalizada_expo_previa`, CatBoost) solo existe a 30 y 365 días.

**Lectura:**
1. **Todas las actualizaciones post‑release mejoran a CatBoost pre‑release** en su horizonte, con IC que no cruza 0. La única comparación inconcluyente es el día 1 frente al pre‑release ajustado por exposición a 365 días (−5,2): con solo el día del estreno, la previsión anual apenas supera al mejor pre‑release.
2. **La ganancia crece con lo observado.** A 365 días, el MAE baja de 415 (antes del estreno) a 360 (día 1), 249 (día 7), 184 (día 30) y 63 (día 180). Es el patrón que describen Szabo y Huberman: el logaritmo de la popularidad temprana y el de la tardía están muy correlacionados [3]. Usar la trayectoria acumulada completa (`qr_tray`) en lugar de un único acumulado mejora los cortes de 7 días en adelante hacia 180 y 365 días, como en Pinto et al. [4].
3. **El sesgo cambia de signo.** Antes del estreno, la mediana infraestima mucho (−182 a 365 d). Tras el día 1, la regresión sobreestima (+108). A partir del día 30, el sesgo es pequeño y negativo (−25 a −10).
4. **El largo plazo es una evaluación aparte y más débil.** Tiene 1.985 canciones de test, solo estrenos del 14‑06‑2017 al 22‑03‑2018 (el segundo año tiene que caber antes del fin del panel), entrenadas con estrenos hasta el 14‑06‑2015. No hay pre‑release de CatBoost para L, así que la referencia es la mediana global. Los post‑release infraestiman de forma sistemática (−42 a −55). En la validación temporal, el MAE fue más del doble que en test (390 frente a 151 en el corte 30), porque la intensidad del panel cambia entre años (bloque A). La comparación es temporalmente defendible, porque todas las etiquetas de entrenamiento maduran antes del corte, pero hay que leerla como orientativa.
5. **Con las banderas del bloque A el resultado se mantiene.** La columna `mae_sin_fecha_posterior` repite el MAE sin las canciones con fecha posterior a la actividad. Las cifras apenas cambian (por ejemplo, 365 d corte 30: 183,5 → 187,1).

## 2. Métodos y selección (sin mirar el test)

En cada (corte *k*, horizonte *h*) se ajustan hasta ocho variantes: 4 métodos × 2 históricos.
- `cohorte`: multiplicador mediano en escala logarítmica, log(1+N_h) = log r + log(1+N_k) (Szabo y Huberman [3]).
- `qr_obs`: regresión de la mediana log(1+N_h) ~ a + b·log(1+N_k) (Koenker y Bassett [5]). Es la referencia de la corrida anual.
- `qr_tray`: igual que `qr_obs`, añadiendo todos los acumulados anteriores (1, 7, 30, 180 y 365 días ≤ corte), como Pinto et al. [4].
- `qr_restante`: predice directamente las escuchas **restantes**, log(1+(N_h − N_k)) ~ log(1+N_k), y suma lo observado.
- Históricos: `todo` (todas las etiquetas maduras) y `reciente` (los dos últimos años de estrenos con etiqueta madura).

**Validación temporal** (`seleccion_validacion_temporal.csv`): para cada (k, h) se valida con los estrenos del año inmediatamente anterior al último estreno maduro (por ejemplo, para h = 365: estrenos del 14‑06‑2015 al 14‑06‑2016). El ajuste usa solo etiquetas maduras al inicio de ese año. Se elige el MAE mínimo y esa elección es la que se usa en test y en la app.

**Regla de madurez:** cada etiqueta de entrenamiento cumple estreno + h ≤ 14‑06‑2017, con h = 730 días para L. En cada fila de evaluación, el modelo solo recibe los acumulados observados hasta su corte.

## 3. Comprobaciones ejecutadas

- **Reproducción de la corrida anual:** con `qr_obs_reciente` a 365 días, el MAE da 360,11 / 252,04 / 187,49 en los cortes 1 / 7 / 30, igual que en E (lo comprueba un `assert`).
- **CatBoost pre‑release sin reentrenar:** se cargan los cinco `.cbm` de noviembre (artista + canción). El MAE coincide con `metricas_comparativa_pre_release.csv`: 12,64 / 54,76 / 114,33 / 270,59 / 415,30.
- **Etiquetas = recuento SQL:** 0 discrepancias en 1, 7, 30, 180 y 365 días entre `features_pre_release.csv` y `A3` (`assert` en el script).
- **Cobertura de L:** coincide con C1 del bloque B (11.759).
- **Finesse:** el script de la app comprueba que el acumulado de la serie diaria es igual al valor observado que usó el modelo en cada corte.

## 4. Archivos (`modelling/post_release/horizontes_provisional_2026-12-08/`)

- **`post_release_horizontes.py`**: script ejecutable.
  `python -I post_release_horizontes.py --entrada <carpeta> --salida <carpeta>`
  La carpeta de entrada debe contener `features_pre_release.csv` (`processed_data/`), `A3_recuento_independiente.csv` (`bloque_A_horizontes/modelled_data/`), `banderas_calidad_A.csv` (`bloque_A_horizontes/processed_data_diagnostico_A/`), los cinco modelos de `model/pre_release/catboost/pre_release_catboost_ambos_{h}d_*.cbm` renombrados como `cb_ambos_{h}.cbm`, y `D5_predicciones_exposicion.csv.gz` (`bloque_D_exposicion/modelled_data/`). Tarda unos 30 segundos. Necesita pandas, numpy, statsmodels y catboost.
- **`metricas_por_corte_y_horizonte.csv`**: una fila por horizonte, corte y método (pre y post). Incluye canciones, artistas, rango de estrenos, media observada, MAE, error medio y mediano con signo, MAE sin fecha posterior a la actividad, Δ frente al pre‑release con IC por artista y veredicto, y Δ frente al pre ajustado por exposición (30 y 365 días). La columna `seleccionado_en_validacion` marca el método que usa la app.
- **`predicciones_por_cancion_h{1,7,30,180,365,L}.csv`**: `predicciones_por_cancion.csv` dividido en **un archivo por horizonte**, porque el archivo completo (36 MB; 8,3 MB comprimido) supera el límite de subida del conector de Drive. Unidos suman 192.780 filas, las mismas que el archivo que genera el script; las columnas son idénticas. Para reconstruirlo: `pd.concat(pd.read_csv(f, dtype={"horizonte": str}) for f in sorted(glob("predicciones_por_cancion_h*.csv")))`. Contienen las 5.670 canciones posteriores al corte presentes en el panel, para cada horizonte y corte. Columnas: `estado` (observado, previsto, sin_cobertura o sin_cobertura_en_corte), `metodo`, `escuchas_observadas_hasta_corte`, `escuchas_futuras_previstas`, `total_previsto`, `total_observado_horizonte`, `cobertura_horizonte`, `error_con_signo` y `en_evaluacion`. Incluyen canciones sin etiqueta del horizonte (`en_evaluacion = False`), que la app puede mostrar pero que no entran en las métricas.
- **`seleccion_validacion_temporal.csv`**: MAE de validación de cada variante y cuál se eligió.
- **`coeficientes_post_release.csv`**: parámetros de cada variante con el número y el rango de estrenos de entrenamiento.
- **`cobertura_largo_plazo.csv`**: embudo del segundo año (16.167 en el panel → 11.759 completos; 6.089 de entrenamiento; 1.985 de 5.670 en test).

### App · `app/H_pulso_musical_provisional_2026-12-08/`
- **`finesse_post_release_horizontes.py`**: entra `H2_pulso_vGpzymn8x5JdRIPU_serie_diaria.csv` y `predicciones_por_cancion.csv`; sale el CSV siguiente.
- **`Finesse_post_release_horizontes.csv`**: 366 días elegidos (0 = antes del estreno, 1..365) × 6 horizontes = 2.196 filas.

| Columna | Cálculo |
|---|---|
| `id`, `artista`, `cancion`, `fecha_estreno` | de `predicciones_por_cancion.csv` (fecha MusicBrainz 2018‑06‑29) |
| `dia_elegido`, `fecha_ultimo_dia_observado` | día del deslizador; fecha = estreno + día − 1 |
| `horizonte`, `dias_horizonte` | 1, 7, 30, 180, 365 o L (días +365 a +729) |
| `estado` | `observado` si el horizonte ya se cerró (h ≤ día); si no, `previsto` |
| `escuchas_observadas` | acumulado de la serie diaria hasta el día elegido, dentro de la ventana h (en L, 0 hasta el día 365) |
| `escuchas_futuras_previstas` | total − observadas |
| `total` | si es observado, el total de la ventana; si es previsto, max(previsión del último corte, observado hasta el día) |
| `dia_que_genero_pronostico` | último corte con modelo disponible ≤ día elegido: 0 (pre), 1, 7, 30, 180 o 365 |
| `metodo` | `pre_catboost_ambos`, `pre_mediana_global` o el método post‑release elegido |
| `total_real_horizonte`, `cobertura_horizonte` | etiqueta real; L no tiene cobertura para *Finesse* (2018‑06‑29 + 729 > 20‑03‑2020) |

Total previsto a 365 días para *Finesse* (real: 1.598): 2.851 en el día 0, 2.949 en el día 1, 2.264 en el día 7, 2.075 en el día 30 y 1.666 en el día 180. Entre dos cortes, por ejemplo el día 10, la app muestra las escuchas observadas del día 10 y la previsión generada el día 7.

## 5. Limitaciones
- Usa las fechas originales. Si el bloque B corrige fechas, basta con volver a ejecutar los dos scripts.
- Los modelos se ajustan una sola vez con la información del 14‑06‑2017. En producción se reajustarían con una ventana móvil, porque la forma de la curva cambia entre cohortes (bloque E y [6]).
- El largo plazo tiene una cobertura de test corta (9 meses de estrenos) y un sesgo negativo.
- Todo está en escuchas del panel. La conversión a streams o ingresos depende del bloque F.

## Fuentes
[1] Moscati, M. et al. (2022). Music4All‑Onion — A Large‑Scale Multi‑Faceted Content‑Centric Music Recommendation Dataset. *CIKM ’22*. https://doi.org/10.1145/3511808.3557656
[2] Schedl, M. et al. (2022). LFM‑2b: A Dataset of Enriched Music Listening Events for Recommender Systems Research and Fairness Analysis. *CHIIR ’22*. https://doi.org/10.1145/3498366.3505791
[3] Szabo, G. y Huberman, B. A. (2010). Predicting the popularity of online content. *Communications of the ACM*, 53(8), 80–88. https://doi.org/10.1145/1787234.1787254 (preprint: https://arxiv.org/abs/0811.0405)
[4] Pinto, H., Almeida, J. M. y Gonçalves, M. A. (2013). Using early view patterns to predict the popularity of YouTube videos. *WSDM ’13* (ACM). https://doi.org/10.1145/2433396.2433443
[5] Koenker, R. y Bassett, G. (1978). Regression Quantiles. *Econometrica*, 46(1), 33–50. https://doi.org/10.2307/1913643
[6] Çimen, A. y Kayış, E. (2021). A Longitudinal Model for Song Popularity Prediction. *DATA 2021*, 96–104. https://doi.org/10.5220/0010607700960104
[7] Cameron, A. C., Gelbach, J. B. y Miller, D. L. (2008). Bootstrap‑based improvements for inference with clustered errors. *Review of Economics and Statistics*, 90(3), 414–427. https://doi.org/10.1162/rest.90.3.414 (bootstrap por clusters, aquí artistas)
