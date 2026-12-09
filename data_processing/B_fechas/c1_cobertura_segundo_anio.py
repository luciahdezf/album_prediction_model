"""C1 · Cobertura del segundo año fijo (días relativos +365 a +729) con las fechas actuales."""
import pandas as pd
B='/mnt/project-files/tfg/bloque_A_horizontes/'
d=pd.read_csv('dataset_pre_release.csv',parse_dates=['fecha_lanzamiento'])
b=pd.read_csv(B+'processed_data_diagnostico_A/banderas_calidad_A.csv')
a3=pd.read_csv(B+'modelled_data/A3_recuento_independiente.csv')[['id','sql_segundo_anio']]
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
r=pd.DataFrame(filas); r.to_csv('C1_cobertura_segundo_anio.csv',index=False); print(r.to_string())
# motivos de pérdida entre las 365d
s=fc[fc.tiene_365d]
print('365d sin y2 completo: fin>FIN', int((s.y2_fin>FIN).sum()))
print('rango fechas con y2 completo', fc.loc[fc.y2_completo,'fecha_lanzamiento'].min(), fc.loc[fc.y2_completo,'fecha_lanzamiento'].max())
print('corte test 2017-06-14: y2 completo en test', int((fc.y2_completo&(fc.fecha_lanzamiento>='2017-06-14')).sum()), 'train', int((fc.y2_completo&(fc.fecha_lanzamiento<'2017-06-14')&fc.tiene_30d).sum()))
print('por año (30d):'); print(s.assign(a=s.fecha_lanzamiento.dt.year).groupby('a').y2_completo.agg(['size','sum']).T.to_string())
