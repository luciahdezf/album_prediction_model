"""B1 · Selección de la muestra piloto de validación de fechas (semilla fija)."""
import pandas as pd, numpy as np, json
B='/mnt/project-files/tfg/bloque_A_horizontes/'
d=pd.read_csv('dataset_pre_release.csv')
b=pd.read_csv(B+'processed_data_diagnostico_A/banderas_calidad_A.csv')
a1=pd.read_csv(B+'modelled_data/A1_panel_por_id.csv')
d=d.merge(b,on='id',how='left').merge(a1,on='id',how='left')
contraste={'EEDpe8A5q7mkaneL':'G1_unico_con_bandera','vGpzymn8x5JdRIPU':'G2_unico_sin_bandera',
 'szJFqsLbYhP1fq3Q':'G2_unico_sin_bandera','oF4ui1Kcnyuy4mON':'G2_unico_sin_bandera'}
lab=d.escuchas_30d.notna()
g1=d[lab & d.flag_fecha_posterior_a_actividad.eq(True)]
g2=d[lab & d.flag_fecha_posterior_a_actividad.eq(False)]
g3=d[(d.estado_musicbrainz=='ambiguo') & (d.escuchas_total>=50)]
print('universos',len(g1),len(g2),len(g3))
rng=np.random.RandomState(20261208)
s1=g1[~g1.id.isin(contraste)].sample(19,random_state=rng)
s2=g2[~g2.id.isin(contraste)].sample(14,random_state=rng)
s3=g3.sample(16,random_state=rng)
m=pd.concat([d[d.id.isin(contraste)].assign(grupo=lambda x:x.id.map(contraste),contraste=True),
 s1.assign(grupo='G1_unico_con_bandera',contraste=False),s2.assign(grupo='G2_unico_sin_bandera',contraste=False),
 s3.assign(grupo='G3_ambiguo_en_panel',contraste=False)])
cols=['id','grupo','contraste','artist','song','album_name','release','duration_ms','spotify_id','estado_musicbrainz','musicbrainz_mbid','fecha_lanzamiento','primer_evento','escuchas_total','cuota_escuchas_previas','flag_fecha_posterior_a_actividad','flag_panel_debil']
m[cols].to_csv('B1_muestra.csv',index=False)
print(m.grupo.value_counts())
json.dump(m[['id','artist','song']].to_dict('records'),open('muestra.json','w'),ensure_ascii=False)
