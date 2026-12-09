"""Valida una muestra de fechas de lanzamiento."""


import argparse
import sys


def seleccionar(argumentos):
    """."""
    import pandas as pd, numpy as np, json
    from pathlib import Path
    B=Path(__file__).resolve().parents[1]
    d=pd.read_csv(B / "processed_data/dataset_pre_release.csv")
    b=pd.read_csv(B / "processed_data/resultados_eda/horizontes_banderas_de_calidad.csv")
    a1=pd.read_csv(B / "processed_data/resultados_eda/horizontes_panel_por_cancion.csv")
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
    m[cols].to_csv(B / "processed_data/resultados_eda/fechas_muestra_de_canciones.csv",index=False)
    print(m.grupo.value_counts())
    json.dump(m[['id','artist','song']].to_dict('records'),open('muestra.json','w'),ensure_ascii=False)


def consultar(argumentos):
    """--muestra CSV [--salida JSON]."""
    import argparse, json, time, urllib.parse, urllib.request
    from pathlib import Path
    import pandas as pd

    ap = argparse.ArgumentParser(); ap.add_argument("--muestra", required=True)
    ap.add_argument("--salida", default="raw_data/musicbrainz/respuestas_api_validacion_fechas.json"); a = ap.parse_args(argumentos[1:])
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


def validar(argumentos):
    """MUESTRA_CSV RESPUESTAS_JSON CARPETA_SALIDA."""
    import json, re, sys, unicodedata
    import pandas as pd

    m = pd.read_csv(argumentos[1]); mb = json.load(open(argumentos[2])); salida = argumentos[3]
    VERSION = re.compile(r"\b(live|en directo|en vivo|remix|rmx|mix|acoustic|acústic|demo|instrumental|karaoke|cover|session|rehearsal|re-?recorded|a cappella|acapella|edit|version|versión|reprise|dub)\b")
    NO_ESTRENO = {"Compilation", "Live", "Remix", "DJ-mix", "Demo", "Mixtape/Street", "Interview"}

    def norm(s):
        s = unicodedata.normalize("NFKC", str(s)).casefold().replace("’", "'").replace("‘", "'").replace("…", "...")
        s = re.sub(r"[^\w\s]", " ", s)
        return " ".join(s.split())

    def base_album(s):
        s = str(s)
        s = re.sub(r"\s*[\(\[][^\)\]]*[\)\]]", " ", s)          # quita (Deluxe…), [10th Anniversary…]
        s = re.sub(r"\s+-\s+(ep|single)\s*$", " ", s, flags=re.I)  # quita " - EP", " - Single"
        return norm(s)

    def album_coincide(a, b):
        a, b = base_album(a), base_album(b)
        return bool(a) and bool(b) and (a == b or (min(len(a), len(b)) >= 5 and (a in b or b in a)))

    filas, cands_out = [], []
    for _, r in m.iterrows():
        recs = mb.get(r.id, [])
        t, art, dur = norm(r.song), norm(r.artist), r.duration_ms
        cands = []
        for x in recs:
            titulo_ok = norm(x["t"]) == t
            artista_ok = norm(x["ac"]) == art or norm(x["ac"]).startswith(art + " ")
            version = bool(VERSION.search(norm(x["d"]))) or (bool(VERSION.search(norm(x["t"]))) and not VERSION.search(t))
            if not (titulo_ok and artista_ok) or version:
                continue
            dd = None if x["l"] is None or pd.isna(dur) else abs(x["l"] - dur) / 1000
            rels = [dict(zip(["rel", "rel_titulo", "fecha", "estado", "pais", "rg", "tipo", "secundarios", "rg_titulo"], y)) for y in x["r"]]
            alb = any(album_coincide(r.album_name, y["rel_titulo"]) or album_coincide(r.album_name, y["rg_titulo"]) for y in rels)
            cands.append(dict(mbid=x["m"], titulo=x["t"], dur_s=None if x["l"] is None else x["l"] / 1000, dif_dur_s=dd,
                              isrc=set(x["isrc"]), album=alb, rels=rels, disamb=x["d"]))
        # 1) identificación de la grabación: álbum + duración; ISRC compartido amplía el grupo; si no hay álbum, solo duración
        dur_ok = lambda c: c["dif_dur_s"] is not None and c["dif_dur_s"] <= 3
        dur_desc = lambda c: c["dif_dur_s"] is None
        S = [c for c in cands if c["album"] and (dur_ok(c) or dur_desc(c))]
        regla = "album+duracion"
        if not S:
            S = [c for c in cands if dur_ok(c)]; regla = "solo_duracion"
        if S and regla == "album+duracion":
            extra = [c for c in cands if c not in S and dur_ok(c)]
            if extra: S += extra; regla += "+duracion"
        if S:
            isrcs = set().union(*[c["isrc"] for c in S])
            extra = [c for c in cands if c not in S and c["isrc"] & isrcs]
            if extra: S += extra; regla += "+isrc"
        # 2) fechas por tipo de edición que contiene la grabación
        eds = [dict(y, mbid=c["mbid"]) for c in S for y in c["rels"]]
        completa = lambda e: len(e["fecha"]) == 10
        estreno = [e for e in eds if completa(e) and e["estado"] in ("Official", "") and e["tipo"] in ("Album", "EP", "Single")
                   and not (set(e["secundarios"].split("|")) & NO_ESTRENO)]
        por_rg = {}
        for e in eds:
            if completa(e): por_rg.setdefault(e["rg"], []).append(e["fecha"])
        def dudosa(e):
            otras = sorted(f for f in por_rg.get(e["rg"], []) if f != e["fecha"])
            if e["fecha"].endswith("-01-01") and any(f[:4] == e["fecha"][:4] for f in otras):
                return "relleno_01_01"
            if otras and len([f for f in por_rg[e["rg"]] if f == e["fecha"]]) == 1 and otras[0] > e["fecha"] and \
               30 < (pd.Timestamp(otras[0]) - pd.Timestamp(e["fecha"])).days <= 365 and \
               isinstance(r.primer_evento, str) and (pd.Timestamp(r.primer_evento) - pd.Timestamp(e["fecha"])).days > 30:
                return "fecha_aislada_sin_actividad_30d"
            return None
        descartadas = sorted({f'{e["fecha"]} ({dudosa(e)}: {e["rel_titulo"][:30]})' for e in estreno if dudosa(e)})
        estreno = [e for e in estreno if not dudosa(e)]
        def minf(lst):
            return min(lst, key=lambda e: e["fecha"]) if lst else None
        e_single = minf([e for e in estreno if e["tipo"] == "Single"])
        e_album = minf([e for e in estreno if e["tipo"] in ("Album", "EP") and album_coincide(r.album_name, e["rg_titulo"])])
        e_album_cualq = minf([e for e in estreno if e["tipo"] in ("Album", "EP")])
        e_reed = minf([e for e in eds if completa(e) and set(e["secundarios"].split("|")) & {"Compilation"}])
        e_deb = minf(estreno)
        regla_fecha = "primera edición oficial de estreno (single, EP o álbum; sin recopilaciones, directos ni remixes)"
        if e_deb is None:
            prim = minf([e for e in eds if completa(e) and e["estado"] in ("Official", "")])
            if prim and "Compilation" in prim["secundarios"] and album_coincide(r.album_name, prim["rg_titulo"]):
                e_deb = prim; regla_fecha = "estreno en recopilación: la primera edición de la grabación es la recopilación que da Music4All"
        parciales = sorted({e["fecha"] for e in eds if e["fecha"] and not completa(e)})
        actual = r.fecha_lanzamiento if isinstance(r.fecha_lanzamiento, str) else ""
        # edición que respalda la fecha actual (si está entre las de la grabación)
        e_act = [e for e in [dict(y, mbid=c["mbid"]) for c in cands for y in c["rels"]] if e["fecha"] == actual]
        e_act_noestreno = any((e["estado"] not in ("Official", "")) or (set(e["secundarios"].split("|")) & NO_ESTRENO) for e in e_act)
        tipo_act = "; ".join(sorted({f'{e["estado"]} {e["tipo"]}{"/" + e["secundarios"] if e["secundarios"] else ""}: {e["rel_titulo"]}' for e in e_act}))[:200]
        if not cands:
            decision, motivo = "sin_resolver", "sin candidatos con mismo título y crédito"
        elif not S:
            decision, motivo = "sin_resolver", "ningún candidato coincide en álbum o duración (≤3 s)"
        elif e_deb is None:
            decision, motivo = "sin_resolver", "la grabación identificada solo tiene fechas incompletas o ediciones no de estreno"
        elif parciales and parciales[0][:4] < e_deb["fecha"][:4]:
            decision, motivo = "sin_resolver", f"hay una edición anterior con fecha incompleta ({parciales[0]})"
        elif actual == "":
            decision, motivo = "recuperada", "grupo ambiguo: fecha de la primera edición de estreno de la grabación identificada"
        elif e_deb["fecha"] == actual:
            decision, motivo = "confirmada", "la primera edición de estreno coincide con la fecha actual"
        elif e_deb["fecha"] > actual and (r.musicbrainz_mbid in {c["mbid"] for c in S}) and not e_act_noestreno:
            decision, motivo = "sin_resolver", "la fecha actual ya no aparece en MusicBrainz para esta grabación y no hay prueba de que sea una edición posterior"
        else:
            decision, motivo = "corregida", "la primera edición de estreno que contiene la grabación es distinta de la fecha actual"
        ev = e_deb or {}
        filas.append(dict(id=r.id, grupo=r.grupo, contraste=r.contraste, artista=r.artist, cancion=r.song, album_music4all=r.album_name,
            anio_music4all=r.release, duracion_m4a_s=None if pd.isna(dur) else round(dur / 1000, 1), estado_cruce=r.estado_musicbrainz,
            mbid_actual=r.musicbrainz_mbid, fecha_actual=actual or None, n_candidatos=len(cands), n_grabaciones_identificadas=len(S),
            regla_identificacion=regla if S else None, mbids_identificados="|".join(c["mbid"] for c in S),
            mbid_actual_en_grupo=(r.musicbrainz_mbid in {c["mbid"] for c in S}) if isinstance(r.musicbrainz_mbid, str) else None,
            isrc=";".join(sorted(set().union(*[c["isrc"] for c in S]))) if S else "",
            fecha_single=(e_single or {}).get("fecha"), fecha_album=(e_album or e_album_cualq or {}).get("fecha"),
            fecha_reedicion_recopilacion=(e_reed or {}).get("fecha"), edicion_fecha_actual=tipo_act,
            fecha_respaldada=ev.get("fecha"), tipo_edicion_respaldo=(ev.get("tipo", "") + ("/" + ev["secundarios"] if ev.get("secundarios") else "")) or None,
            edicion_respaldo=ev.get("rel_titulo"), grabacion_respaldo=ev.get("mbid"),
            evidencia_edicion=f'https://musicbrainz.org/release/{ev["rel"]}' if ev else None,
            evidencia_grabacion=f'https://musicbrainz.org/recording/{ev["mbid"]}' if ev else None,
            anio_respaldo_vs_m4a=(int(ev["fecha"][:4]) - int(r.release)) if ev and not pd.isna(r.release) else None,
            regla_fecha=regla_fecha if ev else None, fechas_descartadas="; ".join(descartadas),
            primer_evento_panel=r.primer_evento if isinstance(r.primer_evento, str) else None,
            dias_primer_evento_vs_respaldada=(pd.Timestamp(r.primer_evento) - pd.Timestamp(ev["fecha"])).days if ev and isinstance(r.primer_evento, str) else None,
            decision=decision, motivo=motivo))
        for c in cands:
            cands_out.append(dict(id=r.id, mbid=c["mbid"], titulo=c["titulo"], dur_s=c["dur_s"], dif_dur_s=c["dif_dur_s"], album=c["album"],
                                  en_grupo=c in S, isrc="|".join(sorted(c["isrc"])), n_ediciones=len(c["rels"]), disamb=c["disamb"],
                                  primera_fecha=min([y["fecha"] for y in c["rels"] if y["fecha"]], default=None)))
    validacion = pd.DataFrame(filas)
    dias = validacion["dias_primer_evento_vs_respaldada"]
    validacion["aviso_panel"] = [
        f"el panel registra escuchas {int(-d)} días antes de la fecha respaldada"
        if pd.notna(d) and d < -30 else "" for d in dias
    ]
    validacion.to_csv(salida + "/fechas_validacion_por_cancion.csv", index=False)
    pd.DataFrame(cands_out).to_csv(salida + "/fechas_candidatos_musicbrainz.csv", index=False)
    print(pd.DataFrame(filas).groupby(["grupo", "decision"]).size())

    decisiones = ["confirmada", "corregida", "recuperada", "sin_resolver"]
    resumen = (pd.crosstab(validacion["grupo"], validacion["decision"])
               .reindex(columns=decisiones, fill_value=0))
    resumen.insert(0, "n", validacion.groupby("grupo").size())
    resumen["con_aviso_panel"] = validacion["aviso_panel"].fillna("").ne("").groupby(validacion["grupo"]).sum()
    resumen.loc["Total"] = resumen.sum()
    resumen.to_csv(salida + "/fechas_resumen_de_validacion_por_grupo.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    comandos = {
        "seleccionar": (seleccionar, ""),
        "consultar": (consultar, "--muestra CSV [--salida JSON]"),
        "validar": (validar, "MUESTRA_CSV RESPUESTAS_JSON CARPETA_SALIDA"),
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
