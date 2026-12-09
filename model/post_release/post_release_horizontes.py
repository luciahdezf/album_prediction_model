"""Post-release · matriz completa de cortes y horizontes (CORRIDA PROVISIONAL, fechas originales).

Amplía post_release_referencia.py (bloque E, 8-12-2026). En cada corte k (cierre del día k; el día 1 es
el del estreno, así que se observan los días relativos 0..k-1) se pronostica el total acumulado a cada
horizonte h > k. Para h <= k el total es observado (si la ventana tiene cobertura).

  Antes del estreno (k=0): h = 1, 7, 30, 180, 365  (pre-release ya entrenado: CatBoost ambos y mediana)
  k = 1:   h = 7, 30, 180, 365          k = 7:  h = 30, 180, 365
  k = 30:  h = 180, 365, L              k = 180: h = 365, L          k = 365: h = L
  L = largo plazo = escuchas ADICIONALES del segundo año, días relativos +365 a +729 (ventana completa).

Entradas (copias; los originales no se tocan):
  features_pre_release.csv           etiquetas 1/7/30/180/365 d de noviembre y variables pre-release
  A3_recuento_independiente.csv      recuento SQL sobre escuchas_diarias.sqlite (bloque A): sql_segundo_anio
  banderas_calidad_A.csv             banderas del bloque A (solo para análisis por subgrupos)
  cb_ambos_{1,7,30,180,365}.cbm      modelos CatBoost pre-release de noviembre (no se reentrenan)
  D5_predicciones_exposicion.csv.gz  pre-release ajustado por exposición (bloque D) a 30 y 365 d
Unidad: escuchas registradas en el panel Music4All-Onion/LFM-2b (Last.fm). No son streams comerciales.
"""
import argparse
from pathlib import Path

import catboost
import numpy as np
import pandas as pd
import statsmodels.api as sm

SEMILLA = 42
CORTE = pd.Timestamp("2017-06-14")
INICIO_PANEL, FIN_PANEL = pd.Timestamp("2005-02-14"), pd.Timestamp("2020-03-20")
HORIZONTES = {"1": 1, "7": 7, "30": 30, "180": 180, "365": 365, "L": 730}  # días hasta que madura la etiqueta
CORTES_OBS = (1, 7, 30, 180, 365)
MATRIZ = [(1, "7"), (1, "30"), (1, "180"), (1, "365"),
          (7, "30"), (7, "180"), (7, "365"),
          (30, "180"), (30, "365"), (30, "L"),
          (180, "365"), (180, "L"),
          (365, "L")]
CATS = ["genres", "key", "mode", "mes_lanzamiento", "dia_semana_lanzamiento"]
CORRIDA = "PROVISIONAL_2026-12-08_fechas_originales_MusicBrainz"

p = argparse.ArgumentParser()
p.add_argument("--entrada", type=Path, required=True, help="carpeta con las entradas descritas arriba")
p.add_argument("--salida", type=Path, required=True)
p.add_argument("--bootstrap", type=int, default=1000)
a = p.parse_args()
a.salida.mkdir(parents=True, exist_ok=True)
E = a.entrada

# ---------------------------------------------------------------- datos y etiquetas
d = pd.read_csv(E / "features_pre_release.csv", dtype={"id": "string"})
d["fecha_lanzamiento"] = pd.to_datetime(d["fecha_lanzamiento"])
a3 = pd.read_csv(E / "A3_recuento_independiente.csv", dtype={"id": "string"})
d = d.merge(a3[["id", "sql_1d", "sql_7d", "sql_30d", "sql_180d", "sql_365d", "sql_segundo_anio"]],
            on="id", how="left", validate="1:1")
ban = pd.read_csv(E / "banderas_calidad_A.csv", dtype={"id": "string"})
d = d.merge(ban[["id", "flag_fecha_posterior_a_actividad", "flag_panel_debil"]], on="id", how="left", validate="1:1")
# Trazabilidad: las etiquetas guardadas coinciden con el recuento SQL independiente.
for h in ("1", "7", "30", "180", "365"):
    s = d[f"escuchas_{h}d"].notna()
    assert (d.loc[s, f"escuchas_{h}d"] == d.loc[s, f"sql_{h}d"]).all(), h
# Segundo año: solo ventanas completas dentro del panel y canciones presentes en el panel (misma regla
# que noviembre: en el panel = aparece en la SQLite). Un cero dentro de la ventana es cero registrado.
en_panel = d["sql_1d"].notna()
completa_L = en_panel & d["fecha_lanzamiento"].ge(INICIO_PANEL) & (
    d["fecha_lanzamiento"] + pd.Timedelta(days=729)).le(FIN_PANEL)
d["escuchas_L"] = d["sql_segundo_anio"].where(completa_L)
Y = {h: d[f"escuchas_{h}d"] if h != "L" else d["escuchas_L"] for h in HORIZONTES}
O = {k: d[f"escuchas_{k}d"] for k in CORTES_OBS}

def total_obs(h):  # parte ya observada del objetivo h en el corte k (L es adicional: 0)
    return (lambda k: O[k] if h != "L" else pd.Series(0.0, index=d.index))

def madura(h, limite):
    return (d["fecha_lanzamiento"] + pd.Timedelta(days=HORIZONTES[h])).le(limite)

# ---------------------------------------------------------------- pre-release (sin reentrenar)
def pred_catboost(h):
    m = catboost.CatBoost(); m.load_model(str(E / f"cb_ambos_{h}.cbm"))
    X = d[m.feature_names_].copy()
    X["genres"] = X["genres"].fillna("desconocido").astype(str)
    for c in CATS[1:]:
        X[c] = X[c].astype(str)
    return pd.Series(np.clip(m.predict(X), 0, None), index=d.index)

PRE = {}
for h in HORIZONTES:
    entreno = Y[h].notna() & madura(h, CORTE)
    PRE[(h, "pre_mediana_global")] = pd.Series(Y[h][entreno].median(), index=d.index)
    if h != "L":
        PRE[(h, "pre_catboost_ambos")] = pred_catboost(h)
d5 = pd.read_csv(E / "D5_predicciones_exposicion.csv.gz", dtype={"id": "string"})
d5 = d5[(d5["variante"] == "normalizada_expo_previa") & (d5["modelo"] == "catboost_ambos")]
for h in ("30", "365"):
    s = d5[d5["horizonte_dias"] == int(h)].set_index("id")["escuchas_previstas"]
    PRE[(h, "pre_catboost_exposicion")] = d["id"].map(s).astype(float)

# ---------------------------------------------------------------- métodos post-release
def disenio(idx, k, metodo):
    cols = {"log_obs_%d" % k: np.log1p(O[k].loc[idx])}
    if metodo == "qr_tray":  # trayectoria acumulada completa hasta el corte (Pinto et al., 2013)
        for j in CORTES_OBS:
            if j < k:
                cols["log_obs_%d" % j] = np.log1p(O[j].loc[idx])
    return sm.add_constant(pd.DataFrame(cols, index=idx), has_constant="add")

METODOS = ["cohorte", "qr_obs", "qr_tray", "qr_restante"]

def aplicable(metodo, k, h):
    if metodo == "qr_tray" and k == 1:
        return False                      # con un solo corte es idéntico a qr_obs
    if metodo == "qr_restante" and h == "L":
        return False                      # en L todo es restante: idéntico a qr_obs
    return True

def ajustar_predecir(fit_idx, pred_idx, k, h, metodo):
    y = Y[h].loc[fit_idx].astype(float)
    obs_fit = total_obs(h)(k).loc[fit_idx]
    obs_pred = total_obs(h)(k).loc[pred_idx].to_numpy(float)
    if metodo == "cohorte":               # Szabo y Huberman (2010): pendiente 1, multiplicador mediano
        r = float(np.median(np.log1p(y) - np.log1p(O[k].loc[fit_idx])))
        pred, params = np.expm1(np.log1p(O[k].loc[pred_idx].to_numpy(float)) + r), {"log_r": r}
    else:                                  # regresión de la mediana en log (Koenker y Bassett, 1978)
        objetivo = np.log1p(y - obs_fit) if metodo == "qr_restante" else np.log1p(y)
        f = sm.QuantReg(objetivo, disenio(fit_idx, k, metodo)).fit(q=0.5, max_iter=5000)
        pred = np.expm1(np.asarray(f.predict(disenio(pred_idx, k, metodo)), float))
        if metodo == "qr_restante":
            pred = obs_pred + np.maximum(pred, 0)
        params = dict(f.params)
    return np.maximum(pred, obs_pred), params   # el total previsto nunca baja de lo ya observado

def ventanas(h, limite):
    """Entrenamientos posibles con etiquetas maduras en `limite`: todo y los dos últimos años maduros."""
    base = Y[h].notna() & madura(h, limite)
    inicio_rec = limite - pd.Timedelta(days=HORIZONTES[h]) - pd.DateOffset(years=2)
    return {"todo": base, "reciente": base & d["fecha_lanzamiento"].ge(inicio_rec)}

# ---------------------------------------------------------------- validación temporal (sin test)
filas_val = []
for k, h in MATRIZ:
    fin_val = CORTE - pd.Timedelta(days=HORIZONTES[h])     # último estreno con etiqueta madura en el corte
    ini_val = fin_val - pd.Timedelta(days=365)
    val = Y[h].notna() & d["fecha_lanzamiento"].between(ini_val, fin_val, inclusive="left")
    for nombre, m in ventanas(h, ini_val).items():
        for metodo in METODOS:
            if not aplicable(metodo, k, h) or m.sum() < 30:
                continue
            pv, _ = ajustar_predecir(d.index[m], d.index[val], k, h, metodo)
            err = pv - Y[h][val].to_numpy(float)
            filas_val.append({"dia_corte": k, "horizonte": h, "metodo": f"{metodo}_{nombre}",
                              "inicio_validacion": ini_val.date(), "fin_validacion": fin_val.date(),
                              "canciones_ajuste": int(m.sum()), "canciones_validacion": int(val.sum()),
                              "mae_validacion": np.abs(err).mean(), "error_medio_con_signo_validacion": err.mean()})
val_tab = pd.DataFrame(filas_val)
val_tab["elegido"] = val_tab.groupby(["dia_corte", "horizonte"])["mae_validacion"].transform("min").eq(val_tab["mae_validacion"])
val_tab.to_csv(a.salida / "seleccion_validacion_temporal.csv", index=False)
ELEGIDO = val_tab[val_tab["elegido"]].set_index(["dia_corte", "horizonte"])["metodo"].to_dict()

# ---------------------------------------------------------------- ajuste final (etiquetas maduras al 14-06-2017)
aplic = d["fecha_lanzamiento"].ge(CORTE)          # canciones posteriores al corte: donde se aplica el modelo
POST, coef = {}, []
for k, h in MATRIZ:
    idx_pred = d.index[aplic & O[k].notna()]
    for nombre, m in ventanas(h, CORTE).items():
        for metodo in METODOS:
            if not aplicable(metodo, k, h):
                continue
            pred, params = ajustar_predecir(d.index[m], idx_pred, k, h, metodo)
            POST[(k, h, f"{metodo}_{nombre}")] = pd.Series(pred, index=idx_pred)
            for par, v in params.items():
                coef.append({"dia_corte": k, "horizonte": h, "metodo": f"{metodo}_{nombre}", "parametro": par,
                             "valor": v, "canciones_entreno": int(m.sum()),
                             "primer_estreno_entreno": d.loc[m, "fecha_lanzamiento"].min().date(),
                             "ultimo_estreno_entreno": d.loc[m, "fecha_lanzamiento"].max().date()})
pd.DataFrame(coef).to_csv(a.salida / "coeficientes_post_release.csv", index=False)

# Reproducción de la corrida anual existente (bloque E): qr_obs_reciente a 365 d.
for k, mae_e in ((1, 360.1081), (7, 252.0399), (30, 187.4911)):
    t = aplic & Y["365"].notna()
    mae = np.abs(POST[(k, "365", "qr_obs_reciente")][d.index[t]] - Y["365"][t]).mean()
    assert abs(mae - mae_e) < 0.01, (k, mae)

# ---------------------------------------------------------------- métricas en los mismos IDs por horizonte
rng = np.random.default_rng(SEMILLA)
def boot_artista(dif, artistas):
    """IC 95 % de la diferencia media emparejada remuestreando artistas (clusters) con reemplazo."""
    codigos, inv = np.unique(artistas, return_inverse=True)
    suma, n = np.bincount(inv, weights=dif), np.bincount(inv).astype(float)
    pesos = rng.multinomial(len(codigos), np.full(len(codigos), 1 / len(codigos)), size=a.bootstrap)
    reps = (pesos @ suma) / (pesos @ n)
    return np.percentile(reps, [2.5, 97.5])

filas = []
for h in HORIZONTES:
    test = aplic & Y[h].notna()
    ids = d.index[test]
    y = Y[h][ids].to_numpy(float)
    art = d.loc[ids, "artist"].fillna("(sin artista)").to_numpy()
    sin_flag = ~d.loc[ids, "flag_fecha_posterior_a_actividad"].fillna(False).astype(bool).to_numpy()
    modelos = [(0, nombre, PRE[(hh, nombre)][ids].to_numpy(float)) for (hh, nombre) in PRE if hh == h]
    for (k, hh, metodo), s in POST.items():
        if hh == h:
            modelos.append((k, metodo, s.reindex(ids).to_numpy(float)))
    ref_nombre = "pre_catboost_ambos" if h != "L" else "pre_mediana_global"
    ref = PRE[(h, ref_nombre)][ids].to_numpy(float)
    expo = PRE.get((h, "pre_catboost_exposicion"))
    expo = None if expo is None else expo[ids].to_numpy(float)
    for k, metodo, pred in modelos:
        ok = ~np.isnan(pred)
        assert ok.all(), (h, k, metodo)
        err = pred - y
        fila = {"horizonte": h, "dia_corte": k, "metodo": metodo,
                "seleccionado_en_validacion": ELEGIDO.get((k, h)) == metodo,
                "canciones": len(ids), "artistas": len(np.unique(art)),
                "estreno_min": d.loc[ids, "fecha_lanzamiento"].min().date(),
                "estreno_max": d.loc[ids, "fecha_lanzamiento"].max().date(),
                "media_observada": y.mean(), "mae": np.abs(err).mean(),
                "error_medio_con_signo": err.mean(), "mediana_error_con_signo": np.median(err),
                "mae_sin_fecha_posterior": np.abs(err[sin_flag]).mean(), "canciones_sin_fecha_posterior": int(sin_flag.sum()),
                "referencia_pre": ref_nombre}
        dif = np.abs(err) - np.abs(ref - y)
        fila["dif_mae_vs_pre"] = dif.mean()
        if k > 0 or metodo != ref_nombre:
            lo, hi = boot_artista(dif, art)
            fila.update(ic95_inf_vs_pre=lo, ic95_sup_vs_pre=hi,
                        veredicto_vs_pre="mejora" if hi < 0 else ("empeora" if lo > 0 else "inconcluyente"))
        if expo is not None and metodo != "pre_catboost_exposicion":
            dif2 = np.abs(err) - np.abs(expo - y)
            lo, hi = boot_artista(dif2, art)
            fila.update(dif_mae_vs_pre_exposicion=dif2.mean(), ic95_inf_vs_pre_exposicion=lo,
                        ic95_sup_vs_pre_exposicion=hi,
                        veredicto_vs_pre_exposicion="mejora" if hi < 0 else ("empeora" if lo > 0 else "inconcluyente"))
        filas.append(fila)
met = pd.DataFrame(filas)
met["corrida"] = CORRIDA
met.to_csv(a.salida / "metricas_por_corte_y_horizonte.csv", index=False)

# ---------------------------------------------------------------- predicciones por canción
base = d.loc[aplic & en_panel, ["id", "artist", "song", "fecha_lanzamiento"]]  # en el panel (SQLite)
filas = []
for h in HORIZONTES:
    cob = Y[h][base.index]
    for k in (0, *CORTES_OBS):
        bloque = base.copy()
        bloque["horizonte"], bloque["dia_corte"] = h, k
        bloque["total_observado_horizonte"] = cob.to_numpy()
        bloque["cobertura_horizonte"] = np.where(cob.notna(), "ventana_completa", "sin_cobertura")
        if h != "L" and k >= HORIZONTES[h]:
            bloque["estado"] = np.where(cob.notna(), "observado", "sin_cobertura")
            bloque["metodo"] = "observado"
            bloque["escuchas_observadas_hasta_corte"] = cob.to_numpy()
            bloque["escuchas_futuras_previstas"] = np.where(cob.notna(), 0.0, np.nan)
            bloque["total_previsto"] = cob.to_numpy()
        elif k == 0:
            nombre = "pre_catboost_ambos" if h != "L" else "pre_mediana_global"
            bloque["estado"], bloque["metodo"] = "previsto", nombre
            bloque["escuchas_observadas_hasta_corte"] = 0.0
            bloque["total_previsto"] = PRE[(h, nombre)][base.index].to_numpy()
            bloque["escuchas_futuras_previstas"] = bloque["total_previsto"]
        elif (k, h) in ELEGIDO:
            metodo = ELEGIDO[(k, h)]
            pred = POST[(k, h, metodo)].reindex(base.index)
            obs = total_obs(h)(k)[base.index].where(pred.notna())
            bloque["estado"] = np.where(pred.notna(), "previsto", "sin_cobertura_en_corte")
            bloque["metodo"] = metodo
            bloque["escuchas_observadas_hasta_corte"] = obs.to_numpy()
            bloque["total_previsto"] = pred.to_numpy()
            bloque["escuchas_futuras_previstas"] = (pred - obs).to_numpy()
        else:
            continue
        filas.append(bloque)
pred = pd.concat(filas, ignore_index=True)
pred["error_con_signo"] = pred["total_previsto"] - pred["total_observado_horizonte"]
pred["en_evaluacion"] = pred["total_observado_horizonte"].notna()
pred["corrida"] = CORRIDA
pred.to_csv(a.salida / "predicciones_por_cancion.csv", index=False, float_format="%.2f")

# ---------------------------------------------------------------- cobertura del largo plazo
cob = pd.DataFrame([
    {"universo": "fecha completa y en el panel", "canciones": int(en_panel.sum()), "segundo_anio_completo": int((en_panel & completa_L).sum())},
    {"universo": "con etiqueta 365d", "canciones": int(Y["365"].notna().sum()), "segundo_anio_completo": int((Y["365"].notna() & completa_L).sum())},
    {"universo": "entrenamiento (fecha + 730 <= 2017-06-14)", "canciones": int((Y["L"].notna() & madura("L", CORTE)).sum()), "segundo_anio_completo": int((Y["L"].notna() & madura("L", CORTE)).sum())},
    {"universo": "test (fecha >= 2017-06-14 y fecha + 729 <= 2020-03-20)", "canciones": int((aplic & en_panel).sum()), "segundo_anio_completo": int((aplic & Y["L"].notna()).sum())},
])
cob.to_csv(a.salida / "cobertura_largo_plazo.csv", index=False)
print(cob.to_string(index=False))
