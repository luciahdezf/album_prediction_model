"""Contrasta las escuchas del panel con las listas de Spotify."""


import argparse
import sys


def extraer_eventos(argumentos):
    """EVENTOS_BZ2 INDICE_TROZO TAMANO_TROZO."""
    import sys, bz2, subprocess
    F, i, CH = argumentos[1], int(argumentos[2]), int(argumentos[3])
    MAG = bytes.fromhex("314159265359")
    size = __import__("os").path.getsize(F)
    f = open(F, "rb")
    def first_magic(byte_off):
        # bit offset of first block magic at or after byte_off (None if past EOF)
        if byte_off >= size: return None
        f.seek(byte_off); W = f.read(3_000_000)
        best = None
        n = int.from_bytes(W, "big")
        for s in range(8):
            y = (n << s).to_bytes(len(W) + 1, "big")
            p = y.find(MAG)
            if p >= 0:
                b = 8 * p - 8 + s
                if best is None or b < best: best = b
        return None if best is None else byte_off * 8 + best
    start_byte = i * CH
    if i == 0: start_byte = 4
    B = first_magic(start_byte)
    E = first_magic((i + 1) * CH)  # next worker start
    if B is None: sys.exit(0)
    end_bit = E if E is not None else size * 8
    a = B // 8
    f.seek(a)
    raw = f.read((end_bit + 64) // 8 - a + 8)
    n = int.from_bytes(raw, "big") << (B % 8)
    sh = n.to_bytes(len(raw) + 1, "big")[1:]
    nbits = end_bit - B
    if E is None:
        data = b"BZh9" + sh  # includes real end-of-stream
    else:
        data = b"BZh9" + sh[: nbits // 8 + 6]  # whole blocks plus part of the next header to flush
    d = bz2.BZ2Decompressor()
    aw = subprocess.Popen(["mawk", "-F", "\t", 'NR==FNR{w[$1]=1;next} FNR>1 && ($2 in w) && length($3)>=19 {c[$2"\t"substr($3,1,10)]++} END{for(k in c) print k"\t"c[k]}', "/tmp/w/ids.txt", "-"], stdin=subprocess.PIPE, stdout=open(f"/tmp/out/p{i:03d}.tsv", "w"))
    STEP = 1 << 20
    first = True
    tot = 0
    try:
        for k in range(0, len(data), STEP):
            o = d.decompress(data[k:k + STEP])
            if first and o:
                o = o[o.find(b"\n") + 1:] if i > 0 else o
                first = False
            tot += len(o)
            aw.stdin.write(o)
    except Exception as e:
        print("err", i, e, file=sys.stderr)
    aw.stdin.close(); aw.wait()
    print(i, B, E, tot, file=sys.stderr)


def analizar(argumentos):
    """--chart CSV --diarias TSV."""
    import argparse
    from pathlib import Path

    import numpy as np
    import pandas as pd
    def spearmanr(a,b): return (pd.Series(list(a)).rank().corr(pd.Series(list(b)).rank()),None)
    def pearsonr(a,b): return (pd.Series(list(a)).corr(pd.Series(list(b))),None)
    raiz = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--chart", type=Path, required=True)
    parser.add_argument("--diarias", type=Path, required=True)
    args = parser.parse_args(argumentos[1:])
    T = raiz / "processed_data/resultados_eda"
    FIN="2020-03-20"
    k=pd.read_csv(args.chart); k=k[k.date<=FIN]
    m=pd.read_csv(raiz / "raw_data/music4all/id_metadata.csv",sep="\t",usecols=["id","spotify_id","release"])
    inf=pd.read_csv(raiz / "raw_data/music4all/id_information.csv",sep="\t")
    d=pd.read_csv(args.diarias,sep="\t",names=["id","fecha","escuchas"]); d=d[(d.fecha>="2005-02-14")&(d.fecha<=FIN)]
    act=pd.read_csv(f"{T}/horizontes_actividad_diaria_del_panel.csv")
    k=k.merge(m[["id","spotify_id"]],left_on="track_id",right_on="spotify_id")
    out={}
    T.mkdir(parents=True, exist_ok=True)
    niveles, ratios, cuotas = [], [], []
    for reg in ["Global","Spain"]:
        kr=k[k.region==reg]
        # panel series for chart days
        x=kr.merge(d,left_on=["id","date"],right_on=["id","fecha"],how="left").fillna({"escuchas":0})
        x=x.merge(act[["fecha","escuchas_panel"]],left_on="date",right_on="fecha",how="left",suffixes=("","_a"))
        # per track over chart days in window
        g=x.groupby("id").agg(dias=("date","size"),streams=("streams","sum"),panel=("escuchas","sum"),primera=("date","min"),ultima=("date","max"),mejor=("rank","min"))
        g["en_panel"]=g.id if False else g.index.isin(d.id.unique())
        g=g.merge(inf.set_index("id")[["artist","song"]],left_index=True,right_index=True)
        g["streams_por_escucha"]=g.streams/g.panel.replace(0,np.nan)
        niveles.append(g.assign(mercado={"Global": "global", "Spain": "espana"}[reg]))
        gp=g[g.en_panel]
        r={"region":reg,"canciones_chart_m4a":len(g),"en_panel":int(g.en_panel.sum()),"con_escuchas_en_dias_chart":int((g.panel>0).sum())}
        h=gp[gp.panel>0]
        r["spearman_total"]=spearmanr(h.streams,h.panel)[0]
        r["pearson_log_total"]=pearsonr(np.log(h.streams),np.log(h.panel))[0]
        # per-day-in-chart rate (controls for days in chart)
        h2=h.assign(sd=h.streams/h.dias,pd_=h.panel/h.dias)
        r["spearman_media_diaria"]=spearmanr(h2.sd,h2.pd_)[0]
        q=h.streams_por_escucha
        r["ratio_p10"],r["ratio_mediana"],r["ratio_p90"]=q.quantile([.1,.5,.9]).round(0)
        r["ratio_p90_p10"]=round(q.quantile(.9)/q.quantile(.1),1)
        # within-track weekly correlation (tracks with >=8 weeks in chart)
        x["sem"]=pd.to_datetime(x.date).dt.to_period("W").astype(str)
        w=x.groupby(["id","sem"]).agg(s=("streams","sum"),p=("escuchas","sum"),a=("escuchas_panel","sum"),n=("date","size")).reset_index()
        w=w[w.n==7]
        cs=[];cn=[]
        for i,gg in w.groupby("id"):
            if len(gg)>=8 and gg.p.sum()>=50:
                cs.append(spearmanr(gg.s,gg.p)[0]); cn.append(spearmanr(gg.s,gg.p/gg.a)[0])
        r["n_series_8sem"]=len(cs); r["rho_intra_mediana"]=np.nanmedian(cs); r["rho_intra_norm_mediana"]=np.nanmedian(cn)
        r["rho_intra_pct_mayor_0.5"]=np.mean(np.array(cs)>0.5)
        # age profile: ratio streams/panel by weeks since first chart day
        x["edad_sem"]=(pd.to_datetime(x.date)-pd.to_datetime(x.groupby("id").date.transform("min"))).dt.days//7
        x["norm"]=x.escuchas/x.escuchas_panel*1e5
        e=x[x.id.isin(h.index)].groupby(x.edad_sem.clip(upper=52)).agg(streams=("streams","sum"),panel=("escuchas","sum"),canciones=("id","nunique"))
        e["streams_por_escucha"]=e.streams/e.panel
        ratios.append(e.assign(mercado={"Global": "global", "Spain": "espana"}[reg]))
        out[reg]=r
        # debut tracks: first chart day after 2017-01-14 and released (m4a) >=2017; compare share wk1 of first 8 weeks
        deb=x[x.groupby("id").date.transform("min")>="2017-01-14"]
        s8=deb[deb.edad_sem<8].groupby(["id","edad_sem"]).agg(s=("streams","sum"),p=("escuchas","sum")).reset_index()
        full=s8.groupby("id").edad_sem.nunique()==8
        s8=s8[s8.id.isin(full[full].index)]
        t=s8.groupby("id").agg(s8=("s","sum"),p8=("p","sum"))
        t1=s8[s8.edad_sem==0].set_index("id")[["s","p"]]
        t=t.join(t1); t=t[t.p8>=20]
        t["cuota_sem1_spotify"]=t.s/t.s8; t["cuota_sem1_panel"]=t.p/t.p8
        cuotas.append(t.assign(mercado={"Global": "global", "Spain": "espana"}[reg]))
        r["n_debut_8sem"]=len(t); r["cuota_sem1_spotify_med"]=t.cuota_sem1_spotify.median(); r["cuota_sem1_panel_med"]=t.cuota_sem1_panel.median()
        r["spearman_cuota_sem1"]=spearmanr(t.cuota_sem1_spotify,t.cuota_sem1_panel)[0] if len(t)>5 else np.nan
    pd.concat(niveles).to_csv(T / "spotify_nivel_por_cancion.csv")
    pd.concat(ratios).to_csv(T / "spotify_ratio_por_edad.csv")
    pd.concat(cuotas).to_csv(T / "spotify_cuota_debut.csv")
    pd.DataFrame(out).to_csv(T / "spotify_resumen_del_contraste.csv")
    print(pd.DataFrame(out).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    comandos = {
        "extraer-eventos": (extraer_eventos, "EVENTOS_BZ2 INDICE_TROZO TAMANO_TROZO"),
        "analizar": (analizar, "--chart CSV --diarias TSV"),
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
