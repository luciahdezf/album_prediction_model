"""Bloque B/C · Extrae series diarias de la muestra y traza eventos brutos -> SQLite (bloque A).

Solo lectura: abre la SQLite en modo inmutable y el .bz2 en streaming. No modifica nada.

Uso (desde la carpeta TFG BA):
  python data_processing/extraer_series_muestra_y_trazar_eventos.py --raiz . --ids processed_data/resultados_eda/fechas_muestra_de_canciones.csv
Salidas: series en processed_data/resultados_eda/ y trazas en processed_data/resultados_eda/.
  fechas_series_diarias_de_la_muestra.csv     id, fecha, escuchas (todas las fechas de la SQLite para los IDs de la muestra)
  horizontes_traza_de_eventos_brutos.csv       por ID y día: eventos contados en el .bz2 frente a la SQLite (solo IDs de traza)
  horizontes_resumen_de_la_traza.txt              cabecera del .bz2, totales y discrepancias
"""
import argparse, bz2, sqlite3, time
from collections import Counter
from pathlib import Path
import pandas as pd

TRAZA = ["vGpzymn8x5JdRIPU", "EEDpe8A5q7mkaneL", "szJFqsLbYhP1fq3Q"]  # Finesse, Breakin' Dishes, Fire On Fire

ap = argparse.ArgumentParser()
ap.add_argument("--raiz", default=".")
ap.add_argument("--ids", required=True)
ap.add_argument("--sin_traza", action="store_true")
a = ap.parse_args()
raiz = Path(a.raiz)
sal = raiz / "processed_data/resultados_eda"; sal.mkdir(parents=True, exist_ok=True)
traza_dir = raiz / "processed_data/resultados_eda"; traza_dir.mkdir(parents=True, exist_ok=True)
ids = sorted(set(pd.read_csv(a.ids)["id"]) | set(TRAZA))

ruta = (raiz / "processed_data" / "escuchas_diarias.sqlite").resolve()
con = sqlite3.connect(f"file:{ruta.as_posix()}?mode=ro&immutable=1", uri=True)
print(pd.read_sql("select name, sql from sqlite_master", con).to_string())
q = f"select id, fecha, escuchas from diarias where id in ({','.join('?' * len(ids))}) order by id, fecha"
series = pd.read_sql(q, con, params=ids)
series.to_csv(sal / "fechas_series_diarias_de_la_muestra.csv", index=False)
print("series:", len(series), "filas,", series.id.nunique(), "IDs")
try:
    print(pd.read_sql("select * from cobertura", con))
except Exception as e:
    print("sin tabla cobertura", e)

if not a.sin_traza:
    t0 = time.time(); cont = Counter(); cab = []; n = 0
    objetivo = {t.encode() for t in TRAZA}
    with bz2.open(raiz / "raw_data" / "music4all" / "userid_trackid_timestamp.tsv.bz2", "rb") as f:
        for linea in f:
            n += 1
            if n <= 3:
                cab.append(linea.decode("utf-8", "replace").rstrip())
            partes = linea.rstrip(b"\r\n").split(b"\t")
            if len(partes) >= 3 and partes[1] in objetivo:
                cont[(partes[1].decode(), partes[2][:10].decode())] += 1
            if n % 20_000_000 == 0:
                print(f"{n:,} líneas · {time.time()-t0:.0f}s", flush=True)
    bruto = pd.DataFrame([(i, d, c) for (i, d), c in cont.items()], columns=["id", "fecha", "eventos_bz2"])
    sq = series[series.id.isin(TRAZA)].rename(columns={"escuchas": "escuchas_sqlite"})
    m = bruto.merge(sq, on=["id", "fecha"], how="outer").fillna({"eventos_bz2": 0, "escuchas_sqlite": 0})
    m["dentro_periodo"] = m.fecha.between("2005-02-14", "2020-03-20")
    m["diferencia"] = m.eventos_bz2 - m.escuchas_sqlite
    m.sort_values(["id", "fecha"]).to_csv(traza_dir / "horizontes_traza_de_eventos_brutos.csv", index=False)
    res = m.groupby(["id", "dentro_periodo"]).agg(eventos_bz2=("eventos_bz2", "sum"), escuchas_sqlite=("escuchas_sqlite", "sum"),
                                                 dias_con_diferencia=("diferencia", lambda s: int((s != 0).sum())))
    with open(traza_dir / "horizontes_resumen_de_la_traza.txt", "w", encoding="utf-8") as o:
        o.write("Cabecera bz2:\n" + "\n".join(cab) + f"\nLíneas leídas: {n:,}\nTiempo: {time.time()-t0:.0f}s\n\n" + res.to_string() + "\n")
    print(res)
