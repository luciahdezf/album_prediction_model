"""Bloque A · Recalcula en pandas (sin SQL) las ventanas de las canciones de contraste y las compara
con la etiqueta guardada en noviembre. Prueba explícitamente los desplazamientos −1, 0, 6, 7, 364 y 365."""
import sys
from pathlib import Path
import pandas as pd

serie_csv, dataset_csv, salida = map(Path, sys.argv[1:4])
FIN_PANEL = pd.Timestamp("2020-03-20"); INICIO_PANEL = pd.Timestamp("2005-02-14")
serie = pd.read_csv(serie_csv, parse_dates=["fecha"], dtype={"id": "string"})
datos = pd.read_csv(dataset_csv, dtype={"id": "string"}).set_index("id")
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
