"""Comprueba la cobertura y calidad de las etiquetas."""


import argparse
import sys


def embudo(argumentos):
    """DATASET_CSV CARPETA_RESULTADOS_EDA."""
    from pathlib import Path
    import pandas as pd

    dataset_csv, md = Path(argumentos[1]), Path(argumentos[2])
    d = pd.read_csv(dataset_csv, dtype={"id": "string"})
    panel = set(pd.read_csv(md / "horizontes_panel_por_cancion.csv", dtype={"id": "string"})["id"])
    d["en_panel"] = d["id"].isin(panel)
    f0 = pd.to_datetime(d["fecha_lanzamiento"])
    N = len(d)
    filas = []
    def paso(nombre, n, denom, nombre_denom):
        filas.append({"paso": nombre, "canciones": int(n), "denominador": int(denom), "sobre": nombre_denom,
                      "%": round(100 * n / denom, 2)})
    est = d["estado_musicbrainz"]
    paso("Catálogo Music4All", N, N, "catálogo")
    paso("Pérdida · coincidencia ambigua (>1 grabación)", est.eq("ambiguo").sum(), N, "catálogo")
    paso("Pérdida · sin coincidencia", est.eq("sin_coincidencia").sum(), N, "catálogo")
    unico = est.isin(["fecha_completa", "fecha_incompleta"])
    paso("Enlace único", unico.sum(), N, "catálogo")
    paso("Pérdida · fecha incompleta (solo año o año-mes)", est.eq("fecha_incompleta").sum(), unico.sum(), "enlace único")
    comp = est.eq("fecha_completa")
    paso("Fecha completa", comp.sum(), unico.sum(), "enlace único")
    paso("Pérdida · cobertura: la canción no aparece en el panel LFM-2b/Onion", (comp & ~d["en_panel"]).sum(), comp.sum(), "fecha completa")
    paso("Pérdida · cobertura: estreno anterior al 14-02-2005", (comp & d["en_panel"] & f0.lt("2005-02-14")).sum(), comp.sum(), "fecha completa")
    paso("Pérdida · cobertura: estreno posterior al 20-03-2020", (comp & d["en_panel"] & f0.gt("2020-03-20")).sum(), comp.sum(), "fecha completa")
    for h in (1, 7, 30, 180, 365):
        paso(f"Con etiqueta {h}d", d[f"cobertura_{h}d"].eq(True).sum(), comp.sum(), "fecha completa")
    paso("Con etiqueta 30d (sobre catálogo)", d["cobertura_30d"].eq(True).sum(), N, "catálogo")
    # Vista alternativa: condicionando primero a estar en el panel
    P = d["en_panel"].sum()
    paso("[vista panel] Canciones con algún evento en el panel", P, N, "catálogo")
    for e in ("ambiguo", "sin_coincidencia", "fecha_incompleta", "fecha_completa"):
        paso(f"[vista panel] {e}", (d["en_panel"] & est.eq(e)).sum(), P, "en panel")
    paso("[vista panel] Con etiqueta 30d", d["cobertura_30d"].eq(True).sum(), P, "en panel")
    t = pd.DataFrame(filas)
    salida = dataset_csv.resolve().parents[1] / "processed_data/resultados_eda"
    salida.mkdir(parents=True, exist_ok=True)
    t.to_csv(salida / "horizontes_canciones_por_filtro.csv", index=False)
    print(t.to_string())


def marcar_calidad(argumentos):
    """DATASET_CSV CARPETA_RESULTADOS_EDA."""
    from pathlib import Path
    import numpy as np
    import pandas as pd

    dataset_csv, md = Path(argumentos[1]), Path(argumentos[2])
    datos = pd.read_csv(dataset_csv, dtype={"id": "string"})
    a1 = pd.read_csv(md / "horizontes_panel_por_cancion.csv", dtype={"id": "string"})
    a2 = pd.read_csv(md / "horizontes_actividad_diaria_del_panel.csv", parse_dates=["fecha"]).set_index("fecha")["escuchas_panel"]
    a3 = pd.read_csv(md / "horizontes_recuento_independiente.csv", dtype={"id": "string"})

    d = datos.merge(a1[["id", "primer_evento", "escuchas_total"]], on="id", how="left") \
             .merge(a3[["id", "primer_evento_rel", "sql_previas_total", "sql_previas_365", "sql_dia_menos1"]], on="id", how="left")
    d["en_panel_music4all_onion"] = d["primer_evento"].notna()
    f0 = pd.to_datetime(d["fecha_lanzamiento"])
    d["diferencia_anio_mb_menos_m4a"] = f0.dt.year - pd.to_numeric(d["release"], errors="coerce")
    d["cuota_escuchas_previas"] = d["sql_previas_total"] / (d["sql_previas_total"] + d["escuchas_365d"])

    # Intensidad del panel: escuchas totales del panel en los 30 días desde el estreno, relativa a la media 2016-2019.
    acum = a2.reindex(pd.date_range("2005-02-14", "2020-03-20"), fill_value=0).cumsum()
    ref_30d = a2.loc["2016-01-01":"2019-12-31"].mean() * 30
    fin30 = f0 + pd.Timedelta(days=29)
    valido = f0.ge("2005-02-14") & fin30.le("2020-03-20")
    panel30 = pd.Series(np.nan, index=d.index)
    panel30[valido] = acum.reindex(fin30[valido]).to_numpy() - acum.reindex(f0[valido] - pd.Timedelta(days=1)).fillna(0).to_numpy()
    d["escuchas_panel_30d"] = panel30
    d["intensidad_panel_30d_vs_2016_2019"] = panel30 / ref_30d
    d["escuchas_30d_por_100k_panel"] = d["escuchas_30d"] / panel30 * 1e5

    # Banderas (umbrales explícitos; ver informe). No eliminan filas.
    d["flag_fecha_posterior_a_actividad"] = d["cuota_escuchas_previas"].gt(0.25) | d["primer_evento_rel"].lt(-365)
    d["flag_panel_debil"] = d["intensidad_panel_30d_vs_2016_2019"].lt(0.5)
    d["flag_sin_eventos_en_ventana_1anio"] = d["primer_evento_rel"].gt(364)
    d["etiqueta_recomendada_30d"] = d["cobertura_30d"].eq(True) & ~d["flag_fecha_posterior_a_actividad"] & ~d["flag_panel_debil"]

    salida = md
    resultados = dataset_csv.resolve().parents[1] / "processed_data/resultados_eda"
    resultados.mkdir(parents=True, exist_ok=True)
    salida.mkdir(exist_ok=True)
    d.drop(columns=["primer_evento", "escuchas_total"]).to_csv(salida / "dataset_pre_release_diagnostico_A.csv", index=False)

    corte = pd.Timestamp("2017-06-14")
    filas = []
    for h in ("1d", "7d", "30d", "180d", "365d"):
        base = d[f"cobertura_{h}"].eq(True)
        for nombre, m in {
            "noviembre (sin cambios)": base,
            "sin fecha posterior a la actividad": base & ~d["flag_fecha_posterior_a_actividad"],
            "sin panel débil": base & ~d["flag_panel_debil"],
            "sin ninguna de las dos": base & ~d["flag_fecha_posterior_a_actividad"] & ~d["flag_panel_debil"],
        }.items():
            v = d.loc[m, f"escuchas_{h}"]
            filas.append({"horizonte": h, "universo": nombre, "canciones": int(m.sum()),
                          "train (<2017-06-14)": int((m & f0.lt(corte)).sum()),
                          "test (>=2017-06-14)": int((m & f0.ge(corte)).sum()),
                          "% ceros": round(100 * v.eq(0).mean(), 2), "mediana": v.median(),
                          "p90": v.quantile(0.9)})
    pd.DataFrame(filas).to_csv(resultados / "horizontes_efecto_de_los_filtros.csv", index=False)
    print(pd.DataFrame(filas).to_string())
    L = d[d["cobertura_30d"].eq(True)]
    print("banderas sobre 30d:", L[["flag_fecha_posterior_a_actividad", "flag_panel_debil", "flag_sin_eventos_en_ventana_1anio"]].sum().to_dict())
    anio = f0.dt.year
    t = L.assign(anio=anio).groupby("anio").agg(n=("id", "size"), intensidad=("intensidad_panel_30d_vs_2016_2019", "median"),
        mediana_30d=("escuchas_30d", "median"), mediana_30d_por_100k=("escuchas_30d_por_100k_panel", "median"),
        pct_ceros_1d=("escuchas_1d", lambda s: round(100 * s.eq(0).mean(), 1)),
        pct_fecha_posterior=("flag_fecha_posterior_a_actividad", lambda s: round(100 * s.mean(), 1)))
    t.to_csv(resultados / "horizontes_etiquetas_por_anio_de_estreno.csv")
    print(t.round(3).to_string())


def contrastar(argumentos):
    """SERIES_CSV DATASET_CSV SALIDA_CSV."""
    from pathlib import Path
    import pandas as pd

    serie_csv, dataset_csv, salida = map(Path, argumentos[1:4])
    FIN_PANEL = pd.Timestamp("2020-03-20"); INICIO_PANEL = pd.Timestamp("2005-02-14")
    serie = pd.read_csv(serie_csv, parse_dates=["fecha"], dtype={"id": "string"})
    datos = pd.read_csv(dataset_csv, dtype={"id": "string"}).set_index("id")
    ids_contraste = {"EEDpe8A5q7mkaneL", "oF4ui1Kcnyuy4mON", "szJFqsLbYhP1fq3Q", "vGpzymn8x5JdRIPU"}
    serie = serie[serie["id"].isin(ids_contraste)]
    filas = []
    for cid, s in serie.groupby("id"):
        g = datos.loc[cid]
        f0 = pd.Timestamp(g["fecha_lanzamiento"])
        r = (s["fecha"] - f0).dt.days
        e = s["escuchas"].to_numpy()
        suma = lambda d, h: int(e[(r >= d) & (r <= h)].sum())
        fila = {
            "id": cid, "artista": g["artist"], "cancion": g["song"], "album_music4all": g["album_name"],
            "anio_music4all": g["release"], "fecha_musicbrainz": f0.date(), "mbid": g["musicbrainz_mbid"],
            "primer_evento_panel": s["fecha"].min().date(), "primer_evento_rel": int(r.min()),
            "ultimo_evento_panel": s["fecha"].max().date(),
            "escuchas_antes_del_estreno": suma(-10**6, -1),
            "dia_menos1": suma(-1, -1), "dia_0": suma(0, 0), "dia_6": suma(6, 6), "dia_7": suma(7, 7),
            "dia_364": suma(364, 364), "dia_365": suma(365, 365),
            "ultimo_dia_ventana_1anio": (f0 + pd.Timedelta(days=364)).date(),
            "inicio_largo_plazo_codigo": max(INICIO_PANEL, f0 + pd.Timedelta(days=365)).date(),
        }
        for h, (d, hh) in {"1d": (0, 0), "7d": (0, 6), "30d": (0, 29), "180d": (0, 179), "365d": (0, 364)}.items():
            cubierta = f0 >= INICIO_PANEL and f0 + pd.Timedelta(days=hh) <= FIN_PANEL
            fila[f"recalc_{h}"] = suma(d, hh) if cubierta else None
            fila[f"guardada_{h}"] = g[f"escuchas_{h}"]
        desde = max(INICIO_PANEL, f0 + pd.Timedelta(days=365))
        fila["recalc_largo_plazo"] = int(s.loc[s["fecha"].between(desde, FIN_PANEL), "escuchas"].sum())
        fila["guardada_largo_plazo"] = g["escuchas_largo_plazo"]
        fila["dias_largo_plazo"] = (FIN_PANEL - desde).days + 1
        fila["guardados_dias_largo_plazo"] = g["dias_observados_largo_plazo"]
        fila["total_panel"] = int(e.sum())
        filas.append(fila)
    t = pd.DataFrame(filas)
    t.to_csv(salida, index=False)
    print(t.T.to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    comandos = {
        "embudo": (embudo, "DATASET_CSV CARPETA_RESULTADOS_EDA"),
        "marcar-calidad": (marcar_calidad, "DATASET_CSV CARPETA_RESULTADOS_EDA"),
        "contrastar": (contrastar, "SERIES_CSV DATASET_CSV SALIDA_CSV"),
    }
    parser.add_argument("comando", choices=comandos)
    if len(sys.argv) < 2 or sys.argv[1] not in comandos:
        parser.epilog = " | ".join(f"{nombre} {uso}" for nombre, (_, uso) in comandos.items())
        parser.parse_args()
        return
    funcion, uso = comandos[sys.argv[1]]
    if sys.argv[2:] in (["-h"], ["--help"]):
        print(f"Uso: {parser.prog} {sys.argv[1]} {uso}")
        return
    funcion(sys.argv[1:])


if __name__ == "__main__":
    main()
