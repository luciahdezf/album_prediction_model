"""C2 · Recalcula en una copia las etiquetas de horizonte con las fechas verificadas en B3.
Misma regla que calcular_escuchas_post_lanzamiento (noviembre): ventana h = días 0..h-1; la etiqueta existe si
fecha >= 2005-02-14, fecha+h-1 <= 2020-03-20 y el ID aparece en el panel; si no hay eventos en la ventana vale 0.
Añade el segundo año fijo (días +365..+729) y la cuota de escuchas previas con la fecha nueva.
Uso: python c2_recalcular_etiquetas.py <B3_validacion_fechas.csv> <dataset_pre_release.csv> <series.csv>[,<series2.csv>] <salida.csv>"""
import sys
import pandas as pd
v = pd.read_csv(sys.argv[1]); d = pd.read_csv(sys.argv[2]).set_index("id")
s = pd.concat([pd.read_csv(p) for p in sys.argv[3].split(",")]).drop_duplicates(["id", "fecha"])
s["fecha"] = pd.to_datetime(s.fecha)
INI, FIN = pd.Timestamp("2005-02-14"), pd.Timestamp("2020-03-20")
H = {"1d": 1, "7d": 7, "30d": 30, "180d": 180, "365d": 365}
filas = []
for _, r in v[v.decision.isin(["corregida", "recuperada", "confirmada"])].iterrows():
    serie = s[s.id == r.id]
    if serie.empty:
        continue
    for momento, fecha in (("antes", r.fecha_actual), ("despues", r.fecha_respaldada)):
        f = {"id": r.id, "artista": r.artista, "cancion": r.cancion, "grupo": r.grupo, "decision": r.decision, "momento": momento,
             "fecha_estreno": fecha}
        if not isinstance(fecha, str):
            filas.append(f); continue
        t0 = pd.Timestamp(fecha); rel = (serie.fecha - t0).dt.days
        for k, h in H.items():
            ok = t0 >= INI and t0 + pd.Timedelta(days=h - 1) <= FIN
            f[f"escuchas_{k}"] = int(serie.escuchas[(rel >= 0) & (rel < h)].sum()) if ok else None
        y2ok = t0 + pd.Timedelta(days=365) >= INI and t0 + pd.Timedelta(days=729) <= FIN
        f["escuchas_segundo_anio"] = int(serie.escuchas[(rel >= 365) & (rel <= 729)].sum()) if y2ok else None
        f["segundo_anio_completo"] = y2ok
        prev = int(serie.escuchas[rel < 0].sum()); a1 = int(serie.escuchas[(rel >= 0) & (rel <= 364)].sum())
        f["escuchas_previas"] = prev; f["cuota_previas_hasta_dia364"] = round(prev / (prev + a1), 4) if prev + a1 else None
        if momento == "antes":   # comprobación: con la fecha actual deben salir las etiquetas guardadas
            f["coincide_con_guardada_30d"] = (f["escuchas_30d"] == d.loc[r.id, "escuchas_30d"]) if pd.notna(d.loc[r.id, "escuchas_30d"]) else f["escuchas_30d"] is None
        filas.append(f)
out = pd.DataFrame(filas); out.to_csv(sys.argv[4], index=False); print(out.to_string())
