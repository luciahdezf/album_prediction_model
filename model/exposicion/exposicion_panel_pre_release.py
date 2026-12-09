"""Bloque D · ¿Explica la exposición al panel parte del error pre-release?

Experimento en copia: no modifica features_pre_release.csv ni los resultados de noviembre.

Entradas (copias locales de Drive / carpeta del proyecto):
  processed_data/features_pre_release.csv
  bloque_A_horizontes/modelled_data/A2_actividad_diaria_panel.csv   (escuchas/día de todo el panel)
  bloque_A_horizontes/processed_data_diagnostico_A/banderas_calidad_A.csv (bandera panel débil a 30 d)

Protocolo idéntico a pre_release_catboost_model.py:
  corte 2017-06-14; entrenamiento = etiqueta madura (fecha + h <= corte);
  test = etiqueta observada y fecha >= corte (IDs fijos en todas las variantes);
  CatBoost «ambos» (22 variables) con los hiperparámetros ganadores de la CV de noviembre.

Exposición de una canción en el horizonte h:
  exposicion_h = media diaria de escuchas del panel en [fecha, fecha + h - 1]
                 / media diaria de referencia 2016-2019 (47.812 escuchas/día).
  Solo se usa en entrenamiento, cuyas ventanas terminan antes del corte.

Uso: python exposicion_panel_pre_release.py <carpeta_datos> <carpeta_salida>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

CORTE = pd.Timestamp("2017-06-14")
HORIZONTES = (30, 365)
UMBRAL_BAJA = 0.5           # mismo umbral que el bloque A (menos de la mitad de la referencia)
UMBRAL_ALTA = 1.5           # control: quita también las ventanas con panel inflado (2011-2014)
SEMILLAS = (42, 1, 2, 3, 4)  # robustez de CatBoost a la semilla
INICIO_RECIENTE = {         # «histórico más reciente»: estrenos desde que el panel se estabiliza
    "reciente_2015": pd.Timestamp("2015-01-01"),
    "reciente_2012": pd.Timestamp("2012-01-01"),
}
PARAMS = {30: dict(depth=4, learning_rate=0.05, iterations=200),
          365: dict(depth=4, learning_rate=0.05, iterations=400)}
VAR_ARTISTA = ["lanzamientos_previos", "dias_desde_ultimo_lanzamiento",
               *[f"mediana_artista_{d}d" for d in (1, 7, 30, 180, 365)],
               *[f"lanzamientos_con_datos_{d}d" for d in (1, 7, 30, 180, 365)]]
VAR_CANCION = ["genres", "key", "mode", "duration_ms", "tempo", "energy", "danceability", "valence"]
VAR_CALENDARIO = ["mes_lanzamiento", "dia_semana_lanzamiento"]
VARIABLES = [*VAR_ARTISTA, *VAR_CANCION, *VAR_CALENDARIO]
CATEGORICAS = ["genres", "key", "mode", "mes_lanzamiento", "dia_semana_lanzamiento"]


def exposicion(fechas: pd.Series, panel: pd.Series, dias: int, ref: float) -> pd.Series:
    """Media diaria del panel en la ventana de la etiqueta / referencia. NaN si la ventana sale del panel."""
    acumulado = panel.cumsum()
    ini = fechas - pd.Timedelta(days=1)
    fin = fechas + pd.Timedelta(days=dias - 1)
    ok = fechas.ge(panel.index.min()) & fin.le(panel.index.max())
    total = acumulado.reindex(fin.where(ok)).to_numpy() - acumulado.reindex(ini.where(ok)).fillna(0).to_numpy()
    out = pd.Series(total / dias / ref, index=fechas.index)
    return out.where(ok)


def exposicion_previa(fechas: pd.Series, panel: pd.Series, ref: float, dias: int = 28) -> pd.Series:
    """Media del panel en los `dias` anteriores al estreno (conocida antes del estreno) / referencia."""
    acumulado = panel.cumsum()
    fin = fechas - pd.Timedelta(days=1)
    ini = fechas - pd.Timedelta(days=dias + 1)
    ok = ini.ge(panel.index.min()) & fin.le(panel.index.max())
    total = acumulado.reindex(fin.where(ok)).to_numpy() - acumulado.reindex(ini.where(ok)).to_numpy()
    return pd.Series(total / dias / ref, index=fechas.index).where(ok)


def ajustar_catboost(x, y, dias, semilla=42):
    m = CatBoostRegressor(loss_function="MAE", random_seed=semilla, thread_count=4, verbose=False,
                          allow_writing_files=False, allow_const_label=True, **PARAMS[dias])
    return m.fit(x, y, cat_features=CATEGORICAS)


def main(carpeta_datos: Path, salida: Path) -> None:
    salida.mkdir(parents=True, exist_ok=True)
    datos = pd.read_csv(carpeta_datos / "features_pre_release.csv", dtype={"id": "string"})
    datos["fecha_lanzamiento"] = pd.to_datetime(datos["fecha_lanzamiento"])
    panel = pd.read_csv(carpeta_datos / "A2_actividad_diaria_panel.csv", parse_dates=["fecha"])
    panel = panel.set_index("fecha")["escuchas_panel"].asfreq("D", fill_value=0)
    ref = panel.loc["2016":"2019"].mean()
    banderas = pd.read_csv(carpeta_datos / "banderas_calidad_A.csv", dtype={"id": "string"},
                           usecols=["id", "flag_panel_debil"])
    datos = datos.merge(banderas, on="id", how="left")
    datos["flag_panel_debil"] = datos["flag_panel_debil"].fillna(False).astype(bool)

    x = datos[VARIABLES].copy()
    for c in CATEGORICAS:
        x[c] = x[c].astype("string").fillna("sin_dato").astype(str)
    fechas = datos["fecha_lanzamiento"]
    datos["exposicion_previa_28d"] = exposicion_previa(fechas, panel, ref)

    metricas, predicciones, muestras, expos, semillas, bootstrap = [], [], [], [], [], []
    for dias in HORIZONTES:
        y = datos[f"escuchas_{dias}d"]
        madura = y.notna() & fechas.add(pd.Timedelta(days=dias)).le(CORTE)
        prueba = y.notna() & fechas.ge(CORTE)
        expo = exposicion(fechas, panel, dias, ref)
        datos[f"exposicion_{dias}d"] = expo
        assert fechas.add(pd.Timedelta(days=dias)).loc[madura].max() <= CORTE
        assert expo.loc[madura].notna().all() and expo.loc[prueba].notna().all()

        variantes = {
            "original": madura,
            **{k: madura & fechas.ge(v) for k, v in INICIO_RECIENTE.items()},
            f"sin_baja_exposicion_{dias}d": madura & expo.ge(UMBRAL_BAJA),
            f"exposicion_0p5_a_1p5_{dias}d": madura & expo.between(UMBRAL_BAJA, UMBRAL_ALTA),
            "sin_panel_debil_30d_bloqueA": madura & ~datos["flag_panel_debil"],
        }
        y_te = y.loc[prueba].to_numpy()
        ids_te = datos.loc[prueba, "id"]
        base = datos.loc[prueba, ["id", "artist", "song", "fecha_lanzamiento"]].assign(
            horizonte_dias=dias, escuchas_observadas=y_te,
            exposicion_ventana=expo.loc[prueba].to_numpy(),
            exposicion_previa_28d=datos.loc[prueba, "exposicion_previa_28d"].to_numpy())

        def registrar(variante, modelo, pred, n_train, nota=""):
            err = pred - y_te
            metricas.append(dict(horizonte_dias=dias, variante=variante, modelo=modelo,
                                 canciones_entreno=int(n_train), canciones_test=len(y_te),
                                 mae=float(np.abs(err).mean()), error_medio_con_signo=float(err.mean()),
                                 mediana_error_con_signo=float(np.median(err)),
                                 pct_sobreestimadas=float((err > 0).mean() * 100), nota=nota))
            predicciones.append(base.assign(variante=variante, modelo=modelo, escuchas_previstas=pred))

        preds_cb = {}
        for nombre, mascara in variantes.items():
            yt = y.loc[mascara]
            muestras.append(dict(horizonte_dias=dias, variante=nombre, canciones_entreno=int(mascara.sum()),
                                 fecha_min=fechas.loc[mascara].min().date(), fecha_max=fechas.loc[mascara].max().date(),
                                 mediana_etiqueta=float(yt.median()), media_etiqueta=float(yt.mean()),
                                 pct_ceros=float(yt.eq(0).mean() * 100),
                                 exposicion_mediana=float(expo.loc[mascara].median()),
                                 excluidas_vs_original=int(madura.sum() - mascara.sum())))
            registrar(nombre, "mediana_global", np.full(len(y_te), yt.median()), mascara.sum())
            m = ajustar_catboost(x.loc[mascara], yt, dias)
            pc = np.maximum(0, m.predict(x.loc[prueba]))
            registrar(nombre, "catboost_ambos", pc, mascara.sum())
            preds_cb[nombre] = pc
            for sem in SEMILLAS[1:]:
                ms = ajustar_catboost(x.loc[mascara], yt, dias, semilla=sem)
                semillas.append(dict(horizonte_dias=dias, variante=nombre, semilla=sem,
                                     mae=float(np.abs(np.maximum(0, ms.predict(x.loc[prueba])) - y_te).mean())))
            semillas.append(dict(horizonte_dias=dias, variante=nombre, semilla=42, mae=float(np.abs(pc - y_te).mean())))
            print(f"{dias} d · {nombre}: {mascara.sum()} canciones de entrenamiento", flush=True)

        # Etiqueta normalizada: y / exposición de su ventana. En test la exposición futura se
        # sustituye por la de los 28 días previos al estreno (conocida antes del estreno).
        yn = (y / expo).loc[madura]
        expo_prev = datos.loc[prueba, "exposicion_previa_28d"].to_numpy()
        registrar("normalizada_expo_previa", "mediana_global", np.full(len(y_te), yn.median()) * expo_prev,
                  madura.sum(), "mediana de y/exposición × exposición de los 28 d previos")
        m = ajustar_catboost(x.loc[madura], yn, dias)
        pn = np.maximum(0, m.predict(x.loc[prueba]))
        registrar("normalizada_expo_previa", "catboost_ambos", pn * expo_prev, madura.sum(),
                  "CatBoost sobre y/exposición × exposición de los 28 d previos")
        preds_cb["normalizada_expo_previa"] = pn * expo_prev
        # Bootstrap pareado (mismas canciones de test): MAE(variante) - MAE(original)
        rng = np.random.default_rng(42)
        idx = rng.integers(0, len(y_te), size=(2000, len(y_te)))
        e0 = np.abs(preds_cb["original"] - y_te)
        for nombre, pv in preds_cb.items():
            if nombre == "original":
                continue
            dif = (np.abs(pv - y_te) - e0)
            bs = dif[idx].mean(axis=1)
            bootstrap.append(dict(horizonte_dias=dias, variante=nombre, modelo="catboost_ambos",
                                  dif_mae_vs_original=float(dif.mean()), ic95_inf=float(np.quantile(bs, .025)),
                                  ic95_sup=float(np.quantile(bs, .975)), pct_bootstrap_mejora=float((bs < 0).mean() * 100)))
        # Cota de referencia NO utilizable en producción: exposición real de la ventana futura.
        expo_real = expo.loc[prueba].to_numpy()
        registrar("normalizada_expo_real_ORACULO", "mediana_global", np.full(len(y_te), yn.median()) * expo_real,
                  madura.sum(), "usa la exposición futura real: solo diagnóstico")
        registrar("normalizada_expo_real_ORACULO", "catboost_ambos", pn * expo_real, madura.sum(),
                  "usa la exposición futura real: solo diagnóstico")

        # Distribución de exposición en entrenamiento y test
        for parte, msk in (("entrenamiento", madura), ("test", prueba)):
            e = expo.loc[msk]
            expos.append(dict(horizonte_dias=dias, particion=parte, canciones=int(msk.sum()),
                              p10=e.quantile(.1), p50=e.median(), p90=e.quantile(.9),
                              pct_baja_lt_0p5=float(e.lt(UMBRAL_BAJA).mean() * 100),
                              pct_alta_gt_1p5=float(e.gt(1.5).mean() * 100)))

    met = pd.DataFrame(metricas)
    pred = pd.concat(predicciones, ignore_index=True)
    # Error por año de estreno del test y por tramo de exposición del test (deriva)
    pred["anio_estreno"] = pred["fecha_lanzamiento"].dt.year
    pred["error"] = pred["escuchas_previstas"] - pred["escuchas_observadas"]
    por_anio = (pred.groupby(["horizonte_dias", "variante", "modelo", "anio_estreno"])
                .agg(canciones=("error", "size"), mae=("error", lambda e: e.abs().mean()),
                     error_medio_con_signo=("error", "mean"), observado_mediana=("escuchas_observadas", "median"),
                     exposicion_media=("exposicion_ventana", "mean")).reset_index())

    met.to_csv(salida / "D1_metricas_exposicion.csv", index=False)
    pd.DataFrame(muestras).to_csv(salida / "D2_muestras_entrenamiento.csv", index=False)
    pd.DataFrame(expos).to_csv(salida / "D3_exposicion_train_test.csv", index=False)
    por_anio.to_csv(salida / "D4_error_por_anio_test.csv", index=False)
    # Formato largo compacto (artista y título se recuperan por id en features_pre_release.csv)
    pred["fecha_lanzamiento"] = pred["fecha_lanzamiento"].dt.date
    pred[["id", "fecha_lanzamiento", "horizonte_dias", "variante", "modelo", "escuchas_observadas",
          "escuchas_previstas", "exposicion_ventana", "exposicion_previa_28d"]].round(3).to_csv(
        salida / "D5_predicciones_exposicion.csv", index=False)
    sem = pd.DataFrame(semillas).groupby(["horizonte_dias", "variante"])["mae"].agg(
        ["mean", "std", "min", "max"]).reset_index().rename(columns={"mean": "mae_media_5_semillas",
        "std": "desviacion", "min": "mae_min", "max": "mae_max"})
    sem.to_csv(salida / "D6_catboost_semillas.csv", index=False)
    pd.DataFrame(bootstrap).to_csv(salida / "D7_bootstrap_vs_original.csv", index=False)
    print(met.round(2).to_string()); print(sem.round(2).to_string()); print(pd.DataFrame(bootstrap).round(2).to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
