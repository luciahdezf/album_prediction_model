"""Bloque B · Consulta la API pública de MusicBrainz (ws/2, búsqueda de grabaciones) para la muestra piloto.

Respeta la política de uso de la API: 1 petición/segundo, User-Agent identificativo y reintentos ante 503
(https://musicbrainz.org/doc/MusicBrainz_API/Rate_Limiting).
Uso (desde la carpeta TFG BA):
  python bloque_B_fechas/modelling/b2_consultar_musicbrainz.py --muestra bloque_B_fechas/modelled_data/B1_muestra.csv
Salida: bloque_B_fechas/modelled_data/B2_mb_busqueda.json  {id_music4all: [grabaciones candidatas con sus ediciones]}
"""
import argparse, json, time, urllib.parse, urllib.request
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--muestra", required=True)
ap.add_argument("--salida", default="bloque_B_fechas/modelled_data/B2_mb_busqueda.json"); a = ap.parse_args()
UA = "TFG-MusicValuation-academic/0.1 ( https://musicbrainz.org/doc/MusicBrainz_API )"
esc = lambda s: s.replace("\\", "\\\\").replace('"', '\\"')
salida = Path(a.salida); res = json.loads(salida.read_text(encoding="utf-8")) if salida.exists() else {}
m = pd.read_csv(a.muestra)
for _, r in m.iterrows():
    if r.id in res:
        continue
    q = f'recording:"{esc(r.song)}" AND artist:"{esc(r.artist)}"'
    url = "https://musicbrainz.org/ws/2/recording?fmt=json&limit=100&query=" + urllib.parse.quote(q)
    for intento in range(10):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"}), timeout=60) as f:
                j = json.load(f)
            break
        except Exception as e:
            print(r.id, "reintento", intento, e, flush=True); time.sleep(3 + 2 * intento)
    else:
        print(r.id, "SIN RESPUESTA"); continue
    res[r.id] = [dict(m=x["id"], t=x["title"], l=x.get("length"), d=x.get("disambiguation", ""), s=x.get("score"),
                      isrc=x.get("isrcs", []),
                      ac="".join(c["name"] + c.get("joinphrase", "") for c in x.get("artist-credit", [])),
                      r=[[y["id"], y.get("title", ""), y.get("date", ""), y.get("status", ""), y.get("country", ""),
                          y.get("release-group", {}).get("id"), y.get("release-group", {}).get("primary-type", "") or "",
                          "|".join(y.get("release-group", {}).get("secondary-types", []) or []),
                          y.get("release-group", {}).get("title", "")] for y in x.get("releases", [])])
                 for x in j.get("recordings", [])]
    salida.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(r.id, r.artist, "-", r.song, ":", len(res[r.id]), "grabaciones", flush=True)
    time.sleep(1.1)
print("Consultadas:", len(res), "de", len(m))
