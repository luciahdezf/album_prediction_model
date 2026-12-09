"""Bloque A · Copia diagnóstica del dataset (experimento). NO cambia ninguna etiqueta de noviembre:
añade columnas que describen la calidad de la fecha y la intensidad del panel para cada canción.

Uso: python marcar_calidad_etiquetas.py <dataset_pre_release.csv> <modelled_data>
Lee A1_panel_por_id.csv, A2_actividad_diaria_panel.csv y A3_recuento_independiente.csv de <modelled_data>.
Escribe processed_data_diagnostico_A/dataset_pre_release_diagnostico_A.csv y A6_efecto_filtros.csv.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

dataset_csv, md = Path(sys.argv[1]), Path(sys.argv[2])
datos = pd.read_csv(dataset_csv, dtype={"id": "string"})
a1 = pd.read_csv(md / "A1_panel_por_id.csv", dtype={"id": "string"})
a2 = pd.read_csv(md / "A2_actividad_diaria_panel.csv", parse_dates=["fecha"]).set_index("fecha")["escuchas_panel"]
a3 = pd.read_csv(md / "A3_recuento_independiente.csv", dtype={"id": "string"})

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

salida = md.parent / "processed_data_diagnostico_A"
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
pd.DataFrame(filas).to_csv(md / "A6_efecto_filtros.csv", index=False)
print(pd.DataFrame(filas).to_string())
L = d[d["cobertura_30d"].eq(True)]
print("banderas sobre 30d:", L[["flag_fecha_posterior_a_actividad", "flag_panel_debil", "flag_sin_eventos_en_ventana_1anio"]].sum().to_dict())
anio = f0.dt.year
t = L.assign(anio=anio).groupby("anio").agg(n=("id", "size"), intensidad=("intensidad_panel_30d_vs_2016_2019", "median"),
    mediana_30d=("escuchas_30d", "median"), mediana_30d_por_100k=("escuchas_30d_por_100k_panel", "median"),
    pct_ceros_1d=("escuchas_1d", lambda s: round(100 * s.eq(0).mean(), 1)),
    pct_fecha_posterior=("flag_fecha_posterior_a_actividad", lambda s: round(100 * s.mean(), 1)))
t.to_csv(md / "A7_etiqueta_por_anio_estreno.csv")
print(t.round(3).to_string())
