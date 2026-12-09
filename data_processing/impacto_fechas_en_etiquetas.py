"""Mide el efecto de las fechas sobre las etiquetas."""


import argparse
import sys


def cobertura(argumentos):
    """."""
    import pandas as pd
    from pathlib import Path
    B=Path(__file__).resolve().parents[1]
    d=pd.read_csv(B / "processed_data/dataset_pre_release.csv",parse_dates=['fecha_lanzamiento'])
    b=pd.read_csv(B / "processed_data/resultados_eda/horizontes_banderas_de_calidad.csv")
    a3=pd.read_csv(B / "processed_data/resultados_eda/horizontes_recuento_independiente.csv")[['id','sql_segundo_anio']]
    d=d.merge(b[['id','en_panel_music4all_onion','flag_fecha_posterior_a_actividad','flag_panel_debil']],on='id',how='left').merge(a3,on='id',how='left')
    INI,FIN=pd.Timestamp('2005-02-14'),pd.Timestamp('2020-03-20')
    fc=d[d.estado_musicbrainz.eq('fecha_completa')].copy()
    fc['en_panel']=fc.en_panel_music4all_onion.eq(True)
    fc['y2_ini']=fc.fecha_lanzamiento+pd.Timedelta(days=365); fc['y2_fin']=fc.fecha_lanzamiento+pd.Timedelta(days=729)
    fc['y2_completo']=fc.en_panel & (fc.y2_ini>=INI) & (fc.y2_fin<=FIN)
    fc['y2_parcial']=fc.en_panel & ~fc.y2_completo & (fc.y2_fin>=INI) & (fc.y2_ini<=FIN)
    fc['lp_actual']=fc.cobertura_largo_plazo.eq(True)
    fc['tiene_30d']=fc.escuchas_30d.notna(); fc['tiene_365d']=fc.escuchas_365d.notna()
    filas=[]
    def fila(nombre,s):
        filas.append(dict(universo=nombre,canciones=len(s),con_largo_plazo_actual=int(s.lp_actual.sum()),
            segundo_anio_completo=int(s.y2_completo.sum()),pct_segundo_anio_completo=round(100*s.y2_completo.mean(),2) if len(s) else None,
            segundo_anio_parcial=int(s.y2_parcial.sum()),
            y2_ceros=int((s.y2_completo & s.sql_segundo_anio.fillna(0).eq(0)).sum()),
            y2_mediana=s.loc[s.y2_completo,'sql_segundo_anio'].fillna(0).median(),
            dias_obs_largo_plazo_min=s.loc[s.lp_actual,'dias_observados_largo_plazo'].min(),
            dias_obs_largo_plazo_max=s.loc[s.lp_actual,'dias_observados_largo_plazo'].max()))
    fila('fecha_completa (26.751)',fc)
    fila('fecha_completa y en panel',fc[fc.en_panel])
    fila('con etiqueta 30d',fc[fc.tiene_30d])
    fila('con etiqueta 365d',fc[fc.tiene_365d])
    s=fc[fc.tiene_30d]
    fila('30d sin fecha posterior a actividad',s[~s.flag_fecha_posterior_a_actividad.eq(True)])
    fila('30d sin panel débil',s[~s.flag_panel_debil.eq(True)])
    fila('30d sin ninguna bandera',s[~s.flag_fecha_posterior_a_actividad.eq(True)&~s.flag_panel_debil.eq(True)])
    fila('estreno anterior al panel (en panel)',fc[fc.en_panel&(fc.fecha_lanzamiento<INI)])
    r=pd.DataFrame(filas); r.to_csv(B / "processed_data/resultados_eda/etiquetas_cobertura_del_segundo_anio.csv",index=False); print(r.to_string())
    # motivos de pérdida entre las 365d
    s=fc[fc.tiene_365d]
    print('365d sin y2 completo: fin>FIN', int((s.y2_fin>FIN).sum()))
    print('rango fechas con y2 completo', fc.loc[fc.y2_completo,'fecha_lanzamiento'].min(), fc.loc[fc.y2_completo,'fecha_lanzamiento'].max())
    print('corte test 2017-06-14: y2 completo en test', int((fc.y2_completo&(fc.fecha_lanzamiento>='2017-06-14')).sum()), 'train', int((fc.y2_completo&(fc.fecha_lanzamiento<'2017-06-14')&fc.tiene_30d).sum()))
    print('por año (30d):'); print(s.assign(a=s.fecha_lanzamiento.dt.year).groupby('a').y2_completo.agg(['size','sum']).T.to_string())


def recalcular(argumentos):
    """VALIDACION_CSV DATASET_CSV SERIES_CSV SALIDA_CSV."""
    import pandas as pd
    v = pd.read_csv(argumentos[1]); d = pd.read_csv(argumentos[2]).set_index("id")
    s = pd.concat([pd.read_csv(p) for p in argumentos[3].split(",")]).drop_duplicates(["id", "fecha"])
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
    out = pd.DataFrame(filas); out.to_csv(argumentos[4], index=False); print(out.to_string())


def resumir(argumentos):
    """RECALCULO_CSV SALIDA_CSV."""
    import pandas as pd
    c = pd.read_csv(argumentos[1]); filas = []
    for dec in ["corregida", "recuperada", "corregida+recuperada"]:
        x = c[c.decision.isin(dec.split("+"))]
        for mom in ["antes", "despues"]:
            y = x[x.momento == mom]
            f = {"conjunto": dec, "momento": mom, "canciones": y.id.nunique()}
            for h in ["1d", "7d", "30d", "365d", "segundo_anio"]:
                col = f"escuchas_{h}"; v = y[col].dropna()
                f[f"con_etiqueta_{h}"] = len(v); f[f"ceros_{h}"] = int((v == 0).sum()); f[f"mediana_{h}"] = v.median() if len(v) else None
            f["mediana_cuota_previas"] = y.cuota_previas_hasta_dia364.median()
            f["suma_escuchas_previas"] = y.escuchas_previas.sum()
            filas.append(f)
    r = pd.DataFrame(filas); r.to_csv(argumentos[2], index=False); print(r.T.to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    comandos = {
        "cobertura": (cobertura, ""),
        "recalcular": (recalcular, "VALIDACION_CSV DATASET_CSV SERIES_CSV SALIDA_CSV"),
        "resumir": (resumir, "RECALCULO_CSV SALIDA_CSV"),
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
