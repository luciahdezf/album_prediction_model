"""Bloque A · Embudo catálogo → etiqueta, con el denominador de cada porcentaje explícito."""
import sys
from pathlib import Path
import pandas as pd

dataset_csv, md = Path(sys.argv[1]), Path(sys.argv[2])
d = pd.read_csv(dataset_csv, dtype={"id": "string"})
panel = set(pd.read_csv(md / "A1_panel_por_id.csv", dtype={"id": "string"})["id"])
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
t.to_csv(md / "A0_embudo.csv", index=False)
print(t.to_string())
