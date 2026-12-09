"""Pulso Musical · Preparación de los datos de la app Dash (DAVD).

Construye en --salida los archivos ligeros que lee app.py. Solo lee: no modifica ningún archivo de entrada.

Uso (Colab, con Drive montado):
    python preparar_datos_app.py --raiz "/content/drive/MyDrive/TFG BA" --salida "<carpeta app>/datos_app" --sqlite-local /content/escuchas_diarias.sqlite
Uso (sin SQLite: se usan las series diarias de muestra de los bloques A, B y H):
    python preparar_datos_app.py --raiz <carpeta> [--raiz <otra carpeta>] --salida datos_app

Cada archivo de entrada se busca por nombre en las rutas relativas conocidas de --raiz y, si no está, en
cualquier subcarpeta (excepto raw_data). Salidas:
    catalogo.parquet          una fila por id del catálogo (todos los IDs), metadatos, cobertura, etiquetas y partición por horizonte
    predicciones.parquet      id, modelo, horizonte, dia_del_modelo, total_previsto, observado/pendiente y estado
    metricas.parquet / .csv   etapa, horizonte, corte, modelo, MAE, canciones de test y referencia de comparación
    series_diarias.parquet    id, dia (1 = estreno), escuchas > 0, días 1..730 (desde la SQLite)  o
    series_muestra.parquet    lo mismo para las canciones con serie exportada en los bloques A, B y H
    resumen_datos.json        recuentos y comprobaciones
Unidad: escuchas registradas en el panel Music4All-Onion / LFM-2b (Last.fm), no streams comerciales.
"""
import argparse
import json
import shutil
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

CORTE = pd.Timestamp("2017-06-14")          # corte histórico de entrenamiento/test de todos los experimentos
PANEL_INICIO = pd.Timestamp("2005-02-14")   # cobertura de escuchas_diarias.sqlite (tabla cobertura)
PANEL_FIN = pd.Timestamp("2020-03-20")
HORIZONTES = ["1", "7", "30", "180", "365", "L"]
DIAS_H = {"1": 1, "7": 7, "30": 30, "180": 180, "365": 365, "L": 730}  # L = segundo año, días relativos 365..729

RUTAS = {  # nombre -> rutas relativas conocidas dentro de la raíz "TFG BA"
    "dataset_pre_release.csv": ["processed_data/dataset_pre_release.csv"],
    "dataset_pre_release_diagnostico_A.csv": ["bloque_A_horizontes/processed_data_diagnostico_A/dataset_pre_release_diagnostico_A.csv"],
    "escuchas_diarias.sqlite": ["processed_data/escuchas_diarias.sqlite"],
    "A3_recuento_independiente.csv": ["bloque_A_horizontes/modelled_data/A3_recuento_independiente.csv"],
    "metricas_por_corte_y_horizonte.csv": ["modelling/post_release/horizontes_provisional_2026-12-08/metricas_por_corte_y_horizonte.csv"],
    "predicciones_catboost_pre_release.csv": ["modelled_data/predicciones_catboost_pre_release.csv"],
    "predicciones_baseline_pre_release.csv": ["modelled_data/predicciones_baseline_pre_release.csv"],
    "metricas_baseline_pre_release.csv": ["modelled_data/metricas_baseline_pre_release.csv"],
    "predicciones_xgboost_pre_release.csv.gz": ["modelled_data/predicciones_xgboost_pre_release.csv.gz"],
    "predicciones_mlp_pre_release.csv.gz": ["modelled_data/predicciones_mlp_pre_release.csv.gz"],
    "metricas_comparativa_pre_release.csv": ["modelled_data/metricas_comparativa_pre_release.csv"],
    "D5_predicciones_exposicion.csv.gz": ["bloque_D_exposicion/modelled_data/D5_predicciones_exposicion.csv.gz"],
    "D1_metricas_exposicion.csv": ["bloque_D_exposicion/modelled_data/D1_metricas_exposicion.csv"],
    "B2_series_diarias_muestra.csv": ["bloque_B_fechas/modelled_data/B2_series_diarias_muestra.csv"],
    "A4_series_canciones_contraste.csv": ["bloque_A_horizontes/modelled_data/A4_series_canciones_contraste.csv"],
    "H2_pulso_vGpzymn8x5JdRIPU_serie_diaria.csv": ["app/H_pulso_musical_provisional_2026-12-08/H2_pulso_vGpzymn8x5JdRIPU_serie_diaria.csv"],
}


def localizar(raices, nombre, obligatorio=True):
    for r in raices:
        for rel in RUTAS.get(nombre, []):
            if (r / rel).exists():
                return r / rel
    for r in raices:
        for p in r.rglob(nombre):
            if "raw_data" not in p.parts:
                return p
    if obligatorio:
        raise FileNotFoundError(nombre)
    return None


def localizar_varios(raices, patron):
    for r in raices:
        rel = r / "modelling/post_release/horizontes_provisional_2026-12-08"
        f = sorted(rel.glob(patron)) if rel.exists() else []
        if not f:
            f = sorted(p for p in r.rglob(patron) if "raw_data" not in p.parts)
        if f:
            return f
    return []


def leer_pred_modelo(raices, nombre):
    """XGBoost/MLP: acepta el .csv.gz de Drive o el .csv sin comprimir."""
    p = localizar(raices, nombre + ".gz", obligatorio=False) or localizar(raices, nombre, obligatorio=False)
    return (pd.read_csv(p, dtype={"id": "string"}), p) if p is not None else (None, None)


# ---------------------------------------------------------------- 1. catálogo
def construir_catalogo(raices, log):
    p = localizar(raices, "dataset_pre_release.csv", obligatorio=False)
    if p is None:  # mismo catálogo con las banderas del bloque A añadidas
        p = localizar(raices, "dataset_pre_release_diagnostico_A.csv")
    log["entradas"]["catalogo"] = str(p)
    d = pd.read_csv(p, dtype={"id": "string"}, low_memory=False)
    assert d["id"].is_unique
    a3 = pd.read_csv(localizar(raices, "A3_recuento_independiente.csv"), dtype={"id": "string"})
    log["entradas"]["A3"] = str(localizar(raices, "A3_recuento_independiente.csv"))
    c = pd.DataFrame({
        "id": d["id"], "cancion": d["song"], "artista": d["artist"], "album": d["album_name"].fillna("(sin álbum)"),
        "genero": d.get("genres"), "estado_fecha": d["estado_musicbrainz"],
        "fecha_estreno": pd.to_datetime(d["fecha_lanzamiento"], errors="coerce"),
    })
    c.loc[c["estado_fecha"] != "fecha_completa", "fecha_estreno"] = pd.NaT
    for h in HORIZONTES[:-1]:
        c[f"cobertura_{h}"] = d[f"cobertura_{h}d"].astype(bool)
        c[f"escuchas_{h}"] = d[f"escuchas_{h}d"].where(c[f"cobertura_{h}"])
    # segundo año: recuento SQL del bloque A (días relativos 365..729), solo si la ventana cabe en el panel
    if "en_panel_music4all_onion" in d.columns:
        c["en_panel"] = d["en_panel_music4all_onion"].astype(bool).values
    else:  # A3 contiene exactamente las canciones con fecha completa que tienen eventos en el panel
        c["en_panel"] = c["id"].isin(set(a3["id"]))
        log["avisos"].append("en_panel derivado de A3 (el catálogo no trae en_panel_music4all_onion).")
    c = c.merge(a3[["id", "sql_segundo_anio"]], on="id", how="left")
    ok_l = c["en_panel"] & c["fecha_estreno"].ge(PANEL_INICIO) & (c["fecha_estreno"] + pd.Timedelta(days=729)).le(PANEL_FIN)
    c["cobertura_L"] = ok_l & c["sql_segundo_anio"].notna()
    c["escuchas_L"] = c.pop("sql_segundo_anio").where(c["cobertura_L"])
    # partición por horizonte: misma regla de madurez que los experimentos (comprobada abajo con particiones_*.csv)
    for h in HORIZONTES:
        n = DIAS_H[h]
        tr = c[f"cobertura_{h}"] & (c["fecha_estreno"] + pd.Timedelta(days=n)).le(CORTE)
        te = c[f"cobertura_{h}"] & c["fecha_estreno"].ge(CORTE)
        c[f"particion_{h}"] = np.select([tr, te], ["entrenamiento", "test"], "no_usada")
    # la columna de búsqueda se calcula al arrancar la app (catalogo.parquet pesa menos)
    for col in ["artista", "album", "estado_fecha", "genero"]:
        c[col] = c[col].astype("string")
    log["recuentos"]["catalogo_ids"] = int(len(c))
    log["recuentos"]["con_fecha_completa"] = int(c["fecha_estreno"].notna().sum())
    log["recuentos"]["con_fecha_y_en_panel"] = int((c["fecha_estreno"].notna() & c["en_panel"]).sum())
    log["recuentos"]["segundo_anio_completo"] = int(c["cobertura_L"].sum())
    log["recuentos"]["particiones"] = {h: c[f"particion_{h}"].value_counts().to_dict() for h in HORIZONTES}
    return c


# ---------------------------------------------------------------- 2. predicciones
def construir_predicciones(raices, cat, log):
    filas = []
    # post-release (y CatBoost pre-release de referencia, corte 0) de la matriz de cortes y horizontes
    archivos = localizar_varios(raices, "predicciones_por_cancion_h*.csv")
    assert archivos, "faltan predicciones_por_cancion_h*.csv"
    log["entradas"]["post_release"] = [str(a) for a in archivos]
    post = pd.concat(pd.read_csv(f, dtype={"id": "string", "horizonte": str}) for f in archivos)
    assert len(post) == 192780 and post["id"].nunique() == 5670, (len(post), post["id"].nunique())
    assert not post.duplicated(["id", "horizonte", "dia_corte"]).any()
    post = post[post["metodo"] != "observado"]      # horizonte ya cerrado en ese corte: no hay previsión que guardar
    modelo = np.where(post["dia_corte"].eq(0),
                      post["metodo"].str.replace("pre_", "", regex=False), "post_release")
    filas.append(pd.DataFrame({
        "id": post["id"], "modelo": modelo, "metodo": post["metodo"], "horizonte": post["horizonte"],
        "dia_del_modelo": post["dia_corte"].astype(int), "total_previsto": post["total_previsto"],
        "observado_hasta_corte": post["escuchas_observadas_hasta_corte"],
        "futuras_previstas": post["escuchas_futuras_previstas"],
        "total_observado_horizonte": post["total_observado_horizonte"],
        "cobertura_horizonte": post["cobertura_horizonte"], "estado": post["estado"],
        "en_evaluacion": post["en_evaluacion"].astype(bool)}))

    def pre(df, modelo_col, h_col, prev_col, fuente):
        out = pd.DataFrame({"id": df["id"].astype("string"), "modelo": df[modelo_col], "metodo": df[modelo_col],
                            "horizonte": df[h_col].astype(int).astype(str), "dia_del_modelo": 0,
                            "total_previsto": df[prev_col].astype(float), "observado_hasta_corte": 0.0})
        out["futuras_previstas"] = out["total_previsto"]
        log["entradas"].setdefault("pre_release", []).append(fuente)
        return out

    # CatBoost (todas las variantes) si el CSV de noviembre está disponible; si no, solo la variante ambos (de post)
    p = localizar(raices, "predicciones_catboost_pre_release.csv", obligatorio=False)
    if p is not None:
        cb = pd.read_csv(p, dtype={"id": "string"})
        cb = cb[cb["modelo"].astype(str).str.startswith("catboost_") & (cb["modelo"] != "catboost_ambos")]   # la variante ambos ya está en la matriz post-release (mismos valores)
        filas.append(pre(cb, "modelo", "horizonte_dias", "escuchas_previstas", str(p)))
    else:
        log["avisos"].append("predicciones_catboost_pre_release.csv no disponible: solo CatBoost artista+canción (de la matriz post-release).")
    for nombre in ["predicciones_xgboost_pre_release.csv", "predicciones_mlp_pre_release.csv"]:
        df, ruta = leer_pred_modelo(raices, nombre)
        if df is None:
            log["avisos"].append(f"{nombre} no disponible")
            continue
        filas.append(pre(df, "modelo", "horizonte_dias", "escuchas_previstas", str(ruta)))
    # medianas: por artista (7 y 30 d, CSV de noviembre); global = mediana de las etiquetas de entrenamiento
    p = localizar(raices, "predicciones_baseline_pre_release.csv", obligatorio=False)
    if p is not None:
        b = pd.read_csv(p, dtype={"id": "string"})
        for h in ["7", "30"]:
            # versión de noviembre (MAE 61,32 y 127,99): distinta de la mediana por artista recalculada en la comparativa
            tmp = b[["id", f"pred_artista_escuchas_{h}d"]].assign(modelo="mediana_artista_nov", h=h)
            filas.append(pre(tmp, "modelo", "h", f"pred_artista_escuchas_{h}d", str(p)))
    test_ids = set(post["id"])
    for h in HORIZONTES[:-1]:
        med = cat.loc[cat[f"particion_{h}"].eq("entrenamiento"), f"escuchas_{h}"].median()
        log["recuentos"].setdefault("mediana_global", {})[h] = float(med)
        tmp = pd.DataFrame({"id": sorted(test_ids), "modelo": "mediana_global", "h": h, "v": med})
        filas.append(pre(tmp, "modelo", "h", "v", "mediana de etiquetas de entrenamiento (catálogo)"))
    # CatBoost ajustado por exposición previa (bloque D), 30 y 365 días
    p = localizar(raices, "D5_predicciones_exposicion.csv.gz", obligatorio=False)
    if p is not None:
        d5 = pd.read_csv(p, dtype={"id": "string"})
        d5 = d5[(d5["variante"] == "normalizada_expo_previa") & (d5["modelo"] == "catboost_ambos")].assign(modelo="catboost_exposicion")
        filas.append(pre(d5, "modelo", "horizonte_dias", "escuchas_previstas", str(p)))

    pr = pd.concat(filas, ignore_index=True)
    # observado real del horizonte y cobertura, desde el catálogo (solo para evaluar; la app nunca lo muestra antes de tiempo)
    largo = cat.melt(id_vars="id", value_vars=[f"escuchas_{h}" for h in HORIZONTES], var_name="horizonte", value_name="obs")
    largo["horizonte"] = largo["horizonte"].str.replace("escuchas_", "", regex=False)
    pr = pr.merge(largo, on=["id", "horizonte"], how="left")
    pr["total_observado_horizonte"] = pr["total_observado_horizonte"].fillna(pr.pop("obs"))
    pr["cobertura_horizonte"] = pr["cobertura_horizonte"].fillna(
        pd.Series(np.where(pr["total_observado_horizonte"].notna(), "ventana_completa", "sin_cobertura"), index=pr.index))
    pr["estado"] = pr["estado"].fillna("previsto")
    if pr["en_evaluacion"].isna().any():
        pr["en_evaluacion"] = pr["en_evaluacion"].fillna(pr["total_observado_horizonte"].notna()).astype(bool)
    pr["dia_del_modelo"] = pr["dia_del_modelo"].astype("int16")
    for col in ["modelo", "metodo", "horizonte", "cobertura_horizonte", "estado"]:
        pr[col] = pr[col].astype("category")
    assert not pr.duplicated(["id", "modelo", "horizonte", "dia_del_modelo"]).any()
    faltan = set(pr["id"]) - set(cat["id"])
    assert not faltan, f"{len(faltan)} IDs de predicciones fuera del catálogo"
    log["recuentos"]["predicciones_filas"] = int(len(pr))
    log["recuentos"]["predicciones_ids"] = int(pr["id"].nunique())
    log["recuentos"]["predicciones_por_modelo"] = pr.groupby("modelo", observed=True).agg(
        filas=("id", "size"), ids=("id", "nunique")).astype(int).to_dict("index")
    return pr


# ---------------------------------------------------------------- 3. métricas
def construir_metricas(raices, pr, log):
    filas = []
    p = localizar(raices, "metricas_comparativa_pre_release.csv")
    m = pd.read_csv(p)
    ref = m[m["modelo"] == "mediana_global"].set_index("horizonte_dias")["mae"]
    for r in m.itertuples():
        filas.append({"etapa": "pre-release", "horizonte": str(r.horizonte_dias), "corte": 0, "modelo": r.modelo,
                      "mae": r.mae, "canciones_test": r.canciones, "referencia": "mediana_global",
                      "mae_referencia": ref[r.horizonte_dias], "seleccionado_en_validacion": np.nan,
                      "ic95_inf": np.nan, "ic95_sup": np.nan, "veredicto": "", "fuente": p.name})
    p = localizar(raices, "metricas_baseline_pre_release.csv", obligatorio=False)
    if p is not None:  # mediana por artista de noviembre: es la que tiene predicciones por canción
        mb = pd.read_csv(p)
        for r in mb[mb["modelo"] == "artista"].itertuples():
            h = int(r.objetivo.split("_")[1].rstrip("d"))
            filas.append({"etapa": "pre-release", "horizonte": str(h), "corte": 0, "modelo": "mediana_artista_nov",
                          "mae": r.mae, "canciones_test": r.canciones_evaluadas, "referencia": "mediana_global",
                          "mae_referencia": ref[h], "seleccionado_en_validacion": np.nan,
                          "ic95_inf": np.nan, "ic95_sup": np.nan, "veredicto": "", "fuente": p.name})
    p = localizar(raices, "D1_metricas_exposicion.csv", obligatorio=False)
    if p is not None:
        d1 = pd.read_csv(p)
        d1 = d1[(d1["variante"] == "normalizada_expo_previa") & (d1["modelo"] == "catboost_ambos")]
        for r in d1.itertuples():
            filas.append({"etapa": "pre-release", "horizonte": str(r.horizonte_dias), "corte": 0, "modelo": "catboost_exposicion",
                          "mae": r.mae, "canciones_test": r.canciones_test, "referencia": "mediana_global",
                          "mae_referencia": ref[r.horizonte_dias], "seleccionado_en_validacion": np.nan,
                          "ic95_inf": np.nan, "ic95_sup": np.nan, "veredicto": "", "fuente": p.name})
    p = localizar(raices, "metricas_por_corte_y_horizonte.csv")
    mp = pd.read_csv(p, dtype={"horizonte": str})
    pre_mae = mp[mp["dia_corte"] == 0].set_index(["horizonte", "metodo"])["mae"]
    for r in mp.itertuples():
        etapa = "pre-release" if r.dia_corte == 0 else "post-release"
        modelo = r.metodo.replace("pre_", "") if r.dia_corte == 0 else r.metodo
        filas.append({"etapa": etapa if etapa == "post-release" else "pre-release (matriz post)",
                      "horizonte": r.horizonte, "corte": int(r.dia_corte), "modelo": modelo, "mae": r.mae,
                      "canciones_test": r.canciones, "referencia": r.referencia_pre.replace("pre_", ""),
                      "mae_referencia": pre_mae.get((r.horizonte, r.referencia_pre), np.nan),
                      "seleccionado_en_validacion": bool(r.seleccionado_en_validacion),
                      "ic95_inf": r.ic95_inf_vs_pre, "ic95_sup": r.ic95_sup_vs_pre,
                      "veredicto": r.veredicto_vs_pre if isinstance(r.veredicto_vs_pre, str) else "", "fuente": p.name})
    me = pd.DataFrame(filas)
    # ¿mismos IDs en todos los modelos de un horizonte? (mismo tamaño de test dentro de cada etapa y horizonte)
    me["mismos_ids_en_horizonte"] = me.groupby(["etapa", "horizonte"])["canciones_test"].transform("nunique").eq(1)
    # recálculo independiente del MAE desde predicciones.parquet (para los modelos que tienen predicciones por canción)
    ev = pr[pr["en_evaluacion"] & pr["total_previsto"].notna() & pr["total_observado_horizonte"].notna()].copy()
    ev["ae"] = (ev["total_previsto"] - ev["total_observado_horizonte"]).abs()
    rec = ev.groupby(["horizonte", "dia_del_modelo", "modelo"], observed=True).agg(mae_recalc=("ae", "mean"), n_recalc=("ae", "size")).reset_index()
    rec["modelo"] = rec["modelo"].astype(str)
    rec.loc[rec["dia_del_modelo"] > 0, "modelo"] = None
    comp = []
    for r in me.itertuples():
        if r.etapa == "post-release":
            sel = ev[(ev["horizonte"] == r.horizonte) & (ev["dia_del_modelo"] == r.corte) & (ev["metodo"] == r.modelo)]
        else:
            sel = ev[(ev["horizonte"] == r.horizonte) & (ev["dia_del_modelo"] == 0) & (ev["modelo"] == r.modelo)]
        comp.append((sel["ae"].mean() if len(sel) else np.nan, len(sel)))
    me["mae_recalculado_app"] = [c[0] for c in comp]
    me["n_recalculado_app"] = [c[1] for c in comp]
    chk = me.dropna(subset=["mae_recalculado_app"])
    chk = chk[chk["n_recalculado_app"] == chk["canciones_test"]]
    log["comprobaciones"]["metricas_recalculadas"] = int(len(chk))
    log["comprobaciones"]["max_dif_mae_recalculado"] = float((chk["mae"] - chk["mae_recalculado_app"]).abs().max())
    return me


# ---------------------------------------------------------------- 4. series diarias
def series_desde_sqlite(ruta, cat, log, lote=2000):
    obj = cat.loc[cat["fecha_estreno"].notna() & cat["en_panel"], ["id", "fecha_estreno"]].copy()
    obj["fecha"] = obj["fecha_estreno"].dt.strftime("%Y-%m-%d")
    partes = []
    t0 = time.time()
    with closing(sqlite3.connect(f"file:{Path(ruta).as_posix()}?mode=ro&immutable=1", uri=True)) as db:
        log["comprobaciones"]["sqlite_cobertura"] = db.execute("SELECT * FROM cobertura").fetchall()
        ids = obj[["id", "fecha"]].itertuples(index=False, name=None)
        ids = list(ids)
        for i in range(0, len(ids), lote):
            trozo = ids[i:i + lote]
            db.execute("DROP TABLE IF EXISTS temp.obj")
            db.execute("CREATE TEMP TABLE obj (id TEXT PRIMARY KEY, fecha TEXT)")
            db.executemany("INSERT INTO obj VALUES (?, ?)", trozo)
            q = """SELECT o.id, CAST(julianday(d.fecha) - julianday(o.fecha) AS INTEGER) + 1 AS dia, d.escuchas
                   FROM obj o JOIN diarias d ON d.id = o.id
                   WHERE d.fecha >= o.fecha AND julianday(d.fecha) - julianday(o.fecha) <= 729"""
            partes.append(pd.read_sql_query(q, db))
            print(f"  series: {min(i + lote, len(ids)):,}/{len(ids):,} canciones · {time.time() - t0:.0f}s", flush=True)
    s = pd.concat(partes, ignore_index=True)
    return s


def series_de_muestra(raices, cat, log):
    partes = []
    fechas = cat.set_index("id")["fecha_estreno"]
    for nombre in ["B2_series_diarias_muestra.csv", "A4_series_canciones_contraste.csv"]:
        p = localizar(raices, nombre, obligatorio=False)
        if p is not None:
            s = pd.read_csv(p, dtype={"id": "string"}, parse_dates=["fecha"])
            partes.append(s[["id", "fecha", "escuchas"]])
            log["entradas"].setdefault("series_muestra", []).append(str(p))
    p = localizar(raices, "H2_pulso_vGpzymn8x5JdRIPU_serie_diaria.csv", obligatorio=False)
    if p is not None:
        s = pd.read_csv(p, dtype={"id": "string"}, parse_dates=["fecha"])
        partes.append(s.loc[s["escuchas"] > 0, ["id", "fecha", "escuchas"]])
        log["entradas"].setdefault("series_muestra", []).append(str(p))
    s = pd.concat(partes).drop_duplicates(["id", "fecha"])
    s["fecha_estreno"] = s["id"].map(fechas)
    s = s.dropna(subset=["fecha_estreno"])
    s["dia"] = (s["fecha"] - s["fecha_estreno"]).dt.days + 1
    s = s[s["dia"].between(1, 730)]
    # solo IDs cuya serie de muestra es completa: el extractor de B2/A4 guarda todas las fechas de la SQLite para esos IDs
    return s[["id", "dia", "escuchas"]]


def verificar_series(s, cat, log, ids_con_serie):
    """Las sumas de la serie por ventana deben ser iguales a las etiquetas guardadas (recuento SQL del bloque A)."""
    c = cat.set_index("id")
    malos = {}
    for h in HORIZONTES:
        n = DIAS_H[h]
        lo = 366 if h == "L" else 1
        tot = s[s["dia"].between(lo, n)].groupby("id")["escuchas"].sum()
        ids = c.index[c[f"cobertura_{h}"] & c.index.isin(list(ids_con_serie))]
        dif = (tot.reindex(ids).fillna(0) - c.loc[ids, f"escuchas_{h}"]).abs()
        malos[h] = int((dif > 1e-9).sum())
        log["comprobaciones"].setdefault("series_ids_comparados", {})[h] = int(len(ids))
    log["comprobaciones"]["series_discrepancias_vs_etiquetas"] = malos
    return malos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", type=Path, action="append", required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--sqlite-local", type=Path, help="copia local de escuchas_diarias.sqlite (más rápida que leer desde Drive)")
    ap.add_argument("--sin-sqlite", action="store_true")
    a = ap.parse_args()
    a.salida.mkdir(parents=True, exist_ok=True)
    log = {"entradas": {}, "recuentos": {}, "comprobaciones": {}, "avisos": [],
           "unidad": "escuchas registradas en el panel Music4All-Onion/LFM-2b (Last.fm)",
           "corte_entrenamiento_test": str(CORTE.date()), "panel": [str(PANEL_INICIO.date()), str(PANEL_FIN.date())]}

    cat = construir_catalogo(a.raiz, log)
    pr = construir_predicciones(a.raiz, cat, log)
    me = construir_metricas(a.raiz, pr, log)

    # series diarias
    origen = None
    if not a.sin_sqlite:
        sq = a.sqlite_local if a.sqlite_local and a.sqlite_local.exists() else localizar(a.raiz, "escuchas_diarias.sqlite", obligatorio=False)
        if sq is not None:
            if a.sqlite_local and not a.sqlite_local.exists():
                print(f"copiando {sq} -> {a.sqlite_local} ...", flush=True)
                shutil.copy(sq, a.sqlite_local)
                sq = a.sqlite_local
            log["entradas"]["sqlite"] = str(sq)
            s = series_desde_sqlite(sq, cat, log)
            origen = "series_diarias.parquet"
    if origen is None:
        s = series_de_muestra(a.raiz, cat, log)
        origen = "series_muestra.parquet"
        log["avisos"].append("Sin SQLite: series diarias exactas solo para las canciones de muestra (bloques A, B y H).")
    s = s[s["escuchas"] > 0].astype({"dia": "int16", "escuchas": "int32"})
    s["id"] = s["id"].astype("string")
    s = s.sort_values(["id", "dia"]).reset_index(drop=True)
    ids_series = set(s["id"].unique())
    if origen == "series_diarias.parquet":   # todas las canciones con fecha y en el panel tienen serie (las que no tienen filas son ceros)
        ids_series = set(cat.loc[cat["fecha_estreno"].notna() & cat["en_panel"], "id"])
    malos = verificar_series(s, cat, log, ids_series)
    cat["serie_diaria"] = cat["id"].isin(ids_series)
    cat["tiene_prevision"] = cat["id"].isin(set(pr["id"]))

    cat.to_parquet(a.salida / "catalogo.parquet", index=False, compression="zstd")
    pr.to_parquet(a.salida / "predicciones.parquet", index=False, compression="zstd")
    me.to_parquet(a.salida / "metricas.parquet", index=False)
    me.to_csv(a.salida / "metricas.csv", index=False)
    s.to_parquet(a.salida / origen, index=False, row_group_size=500_000, compression="zstd")

    log["recuentos"]["series_origen"] = origen
    log["recuentos"]["series_filas"] = int(len(s))
    log["recuentos"]["canciones_con_serie_diaria"] = int(cat["serie_diaria"].sum())
    log["recuentos"]["canciones_con_previsiones"] = int(cat["tiene_prevision"].sum())
    log["recuentos"]["canciones_con_serie_y_previsiones"] = int((cat["serie_diaria"] & cat["tiene_prevision"]).sum())
    log["tamanos_bytes"] = {p.name: p.stat().st_size for p in sorted(a.salida.glob("*.parquet"))}
    (a.salida / "resumen_datos.json").write_text(json.dumps(log, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({k: log[k] for k in ["recuentos", "comprobaciones", "avisos", "tamanos_bytes"]}, indent=1, ensure_ascii=False, default=str))
    assert all(v == 0 for v in malos.values()), f"series distintas de las etiquetas: {malos}"


if __name__ == "__main__":
    main()
