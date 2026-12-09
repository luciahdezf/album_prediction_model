"""Pulso Musical · Finesse (Drake): previsión vigente por día elegido y horizonte (CORRIDA PROVISIONAL).

Entradas:
  H2_pulso_vGpzymn8x5JdRIPU_serie_diaria.csv  serie diaria (días relativos -30..364) extraída de la SQLite
  predicciones_por_cancion.csv                salida de post_release_horizontes.py
Salida: Finesse_post_release_horizontes.csv, una fila por día elegido (0..365) y horizonte.

Convención: el día 1 es el del estreno; elegir el día d = haber cerrado los días relativos 0..d-1.
d = 0 es «antes del estreno». Para cada horizonte h:
  - h <= d: estado «observado», total = escuchas acumuladas en la ventana h (cobertura completa);
  - h >  d: estado «previsto» con el ÚLTIMO corte con modelo disponible c <= d (0 = pre-release;
    1, 7, 30, 180, 365 = post-release). Las observadas siguen el día elegido d; el total previsto es
    max(previsión del corte c, observado hasta d) y las futuras = total - observado.
  - L (segundo año, días +365..+729) es adicional: lo observado de L hasta el día 365 es 0.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--serie", type=Path, required=True)
p.add_argument("--predicciones", type=Path, required=True)
p.add_argument("--salida", type=Path, required=True)
p.add_argument("--id", default="vGpzymn8x5JdRIPU")
a = p.parse_args()

serie = pd.read_csv(a.serie, dtype={"id": "string"})
serie = serie[serie["id"] == a.id].set_index("dia_relativo")
acum = serie["escuchas"].where(serie.index >= 0, 0).cumsum()         # acumulado al cierre de cada día rel.
obs_hasta = lambda dias: float(acum.loc[dias - 1]) if dias > 0 else 0.0  # días relativos 0..dias-1
pr = pd.read_csv(a.predicciones, dtype={"id": "string", "horizonte": "string"})
pr = pr[pr["id"] == a.id]
assert len(pr), "la canción no está en predicciones_por_cancion.csv"
fecha = pd.Timestamp(pr["fecha_lanzamiento"].iloc[0])
HOR = {"1": 1, "7": 7, "30": 30, "180": 180, "365": 365, "L": None}
# Comprobación: el acumulado de la serie coincide con lo observado que usó el modelo en cada corte.
for _, r in pr[(pr["estado"] == "previsto") & (pr["horizonte"] != "L") & (pr["dia_corte"] > 0)].iterrows():
    assert obs_hasta(int(r["dia_corte"])) == r["escuchas_observadas_hasta_corte"], r
cortes = {h: sorted(pr.loc[(pr["horizonte"] == h) & (pr["estado"] == "previsto"), "dia_corte"].astype(int).unique())
          for h in HOR}
filas = []
for dia in range(0, 366):
    for h, dh in HOR.items():
        real = pr.loc[pr["horizonte"] == h, "total_observado_horizonte"].iloc[0]
        fila = {"id": a.id, "artista": pr["artist"].iloc[0], "cancion": pr["song"].iloc[0],
                "fecha_estreno": fecha.date(), "dia_elegido": dia,
                "fecha_ultimo_dia_observado": (fecha + pd.Timedelta(days=dia - 1)).date() if dia else None,
                "horizonte": h, "dias_horizonte": dh if dh else "365-729 (segundo año)",
                "total_real_horizonte": real,
                "cobertura_horizonte": "ventana_completa" if pd.notna(real) else "sin_cobertura"}
        if dh is not None and dia >= dh:
            o = obs_hasta(dh)
            fila.update(estado="observado", escuchas_observadas=o, escuchas_futuras_previstas=0.0,
                        total=o, dia_que_genero_pronostico=None, metodo="observado")
        else:
            c = max(x for x in cortes[h] if x <= dia)
            r = pr[(pr["horizonte"] == h) & (pr["dia_corte"] == c)].iloc[0]
            o = obs_hasta(min(dia, dh)) if dh is not None else 0.0
            total = max(float(r["total_previsto"]), o)
            fila.update(estado="previsto", escuchas_observadas=o, escuchas_futuras_previstas=total - o,
                        total=total, dia_que_genero_pronostico=c, metodo=r["metodo"])
        fila["unidad"] = "escuchas del panel Music4All-Onion/LFM-2b"
        fila["corrida"] = "PROVISIONAL_2026-12-08_fechas_originales_MusicBrainz"
        filas.append(fila)
out = pd.DataFrame(filas)
out.to_csv(a.salida, index=False)
print(out[out["dia_elegido"].isin([0, 1, 7, 10, 30, 180, 365])].pivot(
    index="dia_elegido", columns="horizonte", values="total").round(0))
