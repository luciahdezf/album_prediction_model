"""Pulso Musical · lógica del rediseño (diciembre 2026), sin Dash.

Reglas aprobadas en el rediseño:
- Previsión "antes del estreno" por defecto = el modelo pre-release con menor MAE en test para cada hito
  (CatBoost artista + canción en 1 día, 1 semana y 6 meses; CatBoost ajustado por exposición en 1 mes y 1 año;
  mediana global en el 2.º año, único disponible). Si a una canción le falta esa previsión se usa CatBoost
  artista + canción y, en último término, la mediana global; la app dice siempre qué modelo usa.
- Previsión "actual" = la actualización post-release del último corte k <= día elegido, con el método elegido en
  validación (no en test) para cada corte.
- Convenciones de días: las de datos.py (día 1 = día del estreno; L = días 366-730).
"""
from functools import lru_cache

import numpy as np
import pandas as pd

import datos as D

HITOS = ["1", "7", "30", "180", "365", "L"]
ETIQ = {"1": "1 día", "7": "1 semana", "30": "1 mes", "180": "6 meses", "365": "1 año", "L": "2.º año"}
ETIQ_CORTA = {"1": "1 d", "7": "1 sem", "30": "1 mes", "180": "6 m", "365": "1 año", "L": "2.º año"}
CORTES = [1, 7, 30, 180, 365]

BLOQUES = {"ambos": "Artista + canción", "artista": "Solo con datos del artista", "cancion": "Solo con datos de la canción"}
BLOQUE_NUM = {"artista": 1, "ambos": 2, "cancion": 3}
ALGOS = {"catboost": "CatBoost", "xgboost": "XGBoost", "mlp": "Red neuronal (MLP)"}
NOMBRE = {
    "catboost_ambos": "CatBoost", "catboost_exposicion": "CatBoost ajustado por exposición",
    "mediana_global": "Lo típico: mediana de todas las canciones", "mediana_artista_nov": "Lo típico del artista",
    "xgboost_ambos": "XGBoost", "mlp_ambos": "Red neuronal (MLP)",
}
COLOR = {"real": "#10784d", "pre": "#9aa9a0", "post": "#a45a22", "catboost": "#2f6fbf", "xgboost": "#7a4fb0",
         "mlp": "#1a8f96", "mediana_global": "#c08a12", "mediana_artista_nov": "#b4579a", "catboost_exposicion": "#2f6fbf"}
COLOR_POST_ANTERIOR = ["#e0a070", "#d9b48f", "#c98a5a", "#b97848"]

MET = D.MET
PRE = MET[MET["etapa"] == "pre-release"]
MODELOS_PRED = set(D.PRED["modelo"].unique())


def _mejor_pre():
    mejor = {}
    for h in HITOS[:-1]:
        q = PRE[(PRE["horizonte"] == h) & PRE["modelo"].isin(MODELOS_PRED)].sort_values("mae")
        mejor[h] = q.iloc[0]["modelo"] if len(q) else "catboost_ambos"
    mejor["L"] = "mediana_global"
    return mejor


MEJOR_PRE = _mejor_pre()


def mae(etapa, h, modelo, corte=None):
    q = MET[(MET["etapa"] == etapa) & (MET["horizonte"] == h) & (MET["modelo"] == modelo)]
    if corte is not None:
        q = q[q["corte"] == corte]
    return float(q["mae"].iloc[0]) if len(q) else None


def mae_pre(h, modelo):
    if h == "L":
        return mae("pre-release (matriz post)", "L", modelo)
    return mae("pre-release", h, modelo)


def mae_mejor_pre(h):
    return mae_pre(h, MEJOR_PRE[h])


def post_seleccionado(h, k):
    q = MET[(MET["etapa"] == "post-release") & (MET["horizonte"] == h) & (MET["corte"] == k) & (MET["seleccionado_en_validacion"] == True)]  # noqa: E712
    return q.iloc[0] if len(q) else None


def mejor_post_global():
    """Menor MAE a 1 año entre las actualizaciones elegidas en validación."""
    q = MET[(MET["etapa"] == "post-release") & (MET["horizonte"] == "365") & (MET["seleccionado_en_validacion"] == True)]  # noqa: E712
    r = q.sort_values("mae").iloc[0]
    return int(r["corte"]), float(r["mae"])


# ------------------------------------------------------------------ previsiones de una canción
def _val(p, modelo, h, k=0):
    q = p[(p["modelo"] == modelo) & (p["horizonte"] == h) & (p["dia_del_modelo"] == k)]["total_previsto"].dropna()
    return float(q.iloc[0]) if len(q) else None


def prev_pre(p, h):
    """(valor, modelo) de la previsión antes del estreno para el hito h, con la cadena de respaldo."""
    for m in [MEJOR_PRE[h], "catboost_ambos", "mediana_global"]:
        v = _val(p, m, h)
        if v is not None:
            return v, m
    return None, None


def prev_actual(p, h, d):
    """(valor, k, modelo) de la previsión vigente el día d: último corte post-release k <= d; si no hay, la de antes del estreno."""
    q = p[(p["modelo"] == "post_release") & (p["horizonte"] == h) & (p["dia_del_modelo"] <= d) & (p["dia_del_modelo"] >= 1)]
    q = q.dropna(subset=["total_previsto"])
    if len(q):
        r = q.sort_values("dia_del_modelo").iloc[-1]
        return float(r["total_previsto"]), int(r["dia_del_modelo"]), "post_release"
    v, m = prev_pre(p, h)
    return v, 0, m


def actualizaciones(p, h):
    """{k: valor} de todas las actualizaciones post-release disponibles para el hito h."""
    q = p[(p["modelo"] == "post_release") & (p["horizonte"] == h)].dropna(subset=["total_previsto"])
    return {int(k): float(v) for k, v in zip(q["dia_del_modelo"], q["total_previsto"])}


def edad(cid, fecha):
    f = D.CAT.at[cid, "fecha_estreno"]
    if pd.isna(f):
        return 0
    return int((pd.Timestamp(fecha) - f).days + 1)


def real_hito(cid, h):
    """Escuchas reales del hito (acumulado a h días; en L, solo los días 366-730) o None si no hay cobertura."""
    row = D.CAT.loc[cid]
    if not bool(row[f"cobertura_{h}"]):
        return None
    if h == "L":
        return float(row["escuchas_L"])
    v, _, _ = D.acumulado(cid, D.DIAS_H[h])
    return v


def hitos_cancion(cid, d):
    """Una fila por hito: estado (real / previsto / no_empieza / sin_dato), valor, esperado antes del estreno, días que faltan, corte usado."""
    p = D.preds(cid)
    out = []
    for h in HITOS:
        n = D.DIAS_H[h]
        pre, mpre = prev_pre(p, h)
        if d >= n:
            v = real_hito(cid, h)
            out.append(dict(h=h, estado="real" if v is not None else "sin_dato", valor=v, esperado=pre, modelo_pre=mpre, faltan=0, k=None))
            continue
        v, k, m = prev_actual(p, h, d)
        if v is not None and h != "L":
            obs, _, _ = D.acumulado(cid, d)
            if obs is not None:
                v = max(v, obs)
        estado = "no_empieza" if (h == "L" and d <= 365) else "previsto"
        out.append(dict(h=h, estado=estado if v is not None else "sin_prevision", valor=v, esperado=pre, modelo_pre=mpre,
                        faltan=n - d, k=k, modelo=m))
    return out


def puntos_pre(p, modelo=None, hasta=365):
    """[(día, acumulado)] de un modelo pre-release (o del mejor por hito si modelo es None). El 2.º año se dibuja en 730 = 1 año + L."""
    pts = [(0, 0.0)]
    v365 = None
    for h in HITOS[:-1]:
        v = prev_pre(p, h)[0] if modelo is None else _val(p, modelo, h)
        if v is not None:
            pts.append((D.DIAS_H[h], v))
            if h == "365":
                v365 = v
    if hasta > 365 and v365 is not None:
        vl = prev_pre(p, "L")[0] if modelo is None else _val(p, modelo, "L")
        if vl is not None:
            pts.append((730, v365 + vl))
    return pts


def puntos_actual(cid, d, hasta=365, k_fijo=None):
    """[(día, acumulado)] de la previsión vigente el día d (o de la actualización del día k_fijo), empezando en lo real del día d."""
    p = D.preds(cid)
    base_dia = d if k_fijo is None else k_fijo
    obs, _, _ = D.acumulado(cid, base_dia)
    pts = [(base_dia, obs)] if obs is not None and base_dia > 0 else []
    vals = {}
    for h in HITOS:
        n = D.DIAS_H[h]
        if n <= base_dia:
            continue
        if k_fijo is None:
            v, k, m = prev_actual(p, h, d)
            if k == 0:
                v = None
        else:
            v = actualizaciones(p, h).get(k_fijo)
        if v is not None:
            vals[h] = v
    for h in HITOS[:-1]:
        if h in vals:
            pts.append((D.DIAS_H[h], max(vals[h], obs or 0)))
    if hasta > 365 and "L" in vals:
        v365 = vals.get("365")
        if v365 is None and base_dia >= 365:
            v365 = real_hito(cid, "365")
        if v365 is not None:
            pts.append((730, v365 + vals["L"]))
    return pts if len(pts) > 1 else []


def metodo_texto(k):
    return {1: "Usa las escuchas del día del estreno", 7: "Usa las escuchas de la primera semana", 30: "Usa las escuchas del primer mes",
            180: "Usa las escuchas de los 6 primeros meses", 365: "Usa las escuchas del primer año"}.get(k, f"Usa las escuchas hasta el día {k}")


# ------------------------------------------------------------------ álbum
@lru_cache(maxsize=256)
def album(key):
    """Canciones del álbum en el panel con fecha. Devuelve (fecha_album, principales, aparte)."""
    s = D.canciones_grupo("albums", key)
    s = s[s["en_panel"] & s["fecha_estreno"].notna()]
    if not len(s):
        return None, s, s
    f = s["fecha_estreno"].mode().iloc[0]
    princ = s[(s["fecha_estreno"] == f)]
    return f, princ, s[s["fecha_estreno"] != f]


def album_resumen(key, d):
    f, princ, aparte = album(key)
    ids = list(princ.index)
    con_prev = [c for c in ids if len(D.preds(c))]
    real = np.zeros(731)
    for c in ids:
        s = D.acumulado_serie(c)
        if s is not None:
            real += s
    hitos, esperado, actual = [], {}, {}
    for h in HITOS:
        n = D.DIAS_H[h]
        pre = [prev_pre(D.preds(c), h)[0] for c in con_prev]
        esperado[h] = sum(v for v in pre if v is not None) if any(v is not None for v in pre) else None
        if d >= n:
            v = sum(real_hito(c, h) or 0 for c in ids) if all(real_hito(c, h) is not None for c in ids) else None
            hitos.append(dict(h=h, estado="real" if v is not None else "sin_dato", valor=v, esperado=esperado[h], faltan=0))
        else:
            vs = [prev_actual(D.preds(c), h, d) for c in con_prev]
            v = sum(x[0] for x in vs if x[0] is not None) if vs else None
            ks = sorted({x[1] for x in vs})
            if v is not None and h != "L":
                v = max(v, float(real[min(d, 730)]))
            actual[h] = v
            hitos.append(dict(h=h, estado=("no_empieza" if h == "L" and d <= 365 else "previsto") if v is not None else "sin_prevision",
                              valor=v, esperado=esperado[h], faltan=n - d, k=ks[-1] if ks else 0))
    canciones = []
    for c in ids:
        r = D.CAT.loc[c]
        hasta = min(d, 730)
        v, _, _ = D.acumulado(c, hasta)
        p = D.preds(c)
        h_cmp = next((h for h in ["365", "180", "30", "7", "1"] if D.DIAS_H[h] <= max(d, 1)), "1")
        h_cmp = h_cmp if d >= 1 else "1"
        canciones.append(dict(id=c, cancion=r["cancion"], real=v, esperado_dia=_esperado_en_dia(p, d),
                              prev_1a=prev_actual(p, "365", d)[0] if d < 365 else real_hito(c, "365")))
    canciones.sort(key=lambda x: -(x["real"] or 0))
    return dict(fecha=f, ids=ids, con_prev=con_prev, aparte=aparte, real=real, hitos=hitos, esperado=esperado, canciones=canciones)


def _esperado_en_dia(p, d):
    """Previsión antes del estreno del hito cerrado más reciente al día d (para comparar con lo real)."""
    hs = [h for h in HITOS[:-1] if D.DIAS_H[h] <= d]
    if not hs:
        return None, None
    h = hs[-1]
    return prev_pre(p, h)[0], h


# ------------------------------------------------------------------ artista
def artista_resumen(nombre, h, fecha):
    s = D.canciones_grupo("artists", nombre)
    s = s[s["en_panel"] & s["fecha_estreno"].notna()]
    n = D.DIAS_H[h]
    filas = []
    for c, r in s.iterrows():
        cerrado = edad(c, fecha) >= n and bool(r[f"cobertura_{h}"])
        real = real_hito(c, h) if cerrado else None
        pre, m = prev_pre(D.preds(c), h)
        filas.append(dict(id=c, cancion=r["cancion"], album=r["album"], album_key=r["album_key"], fecha=r["fecha_estreno"],
                          real=real, esperado=pre if real is not None else None))
    df = pd.DataFrame(filas)
    if not len(df):
        return None
    comp = df.dropna(subset=["real", "esperado"])
    df["fecha_album"] = df.groupby("album_key")["fecha"].transform(lambda x: x.mode().iloc[0])
    lan = df.groupby("album_key").agg(album=("album", "first"), fecha=("fecha_album", "first"), n=("id", "size"),
                                      real=("real", lambda x: x.sum(min_count=1)), n_real=("real", "count")).sort_values("fecha")
    ce = comp.groupby("album_key").agg(real_c=("real", "sum"), esp=("esperado", "sum"), n_c=("id", "size"))
    lan = lan.join(ce)
    return dict(df=df, comp=comp, lan=lan, n_lan=df["album_key"].nunique())


# ------------------------------------------------------------------ modelos
def tabla_bloques(h):
    """{(bloque, algoritmo): mae} para el hito h (vacío en L)."""
    out = {}
    for b in BLOQUES:
        for a in ALGOS:
            v = mae_pre(h, f"{a}_{b}")
            if v is not None:
                out[(b, a)] = v
    return out


def veredicto(h, modelo, etapa="pre-release (matriz post)"):
    q = MET[(MET["etapa"] == etapa) & (MET["horizonte"] == h) & (MET["modelo"] == modelo)]
    if not len(q):
        return None
    r = q.iloc[0]
    return dict(v=r["veredicto"], lo=r["ic95_inf"], hi=r["ic95_sup"], ref=r["referencia"])


def errores_por_corte(h):
    """[(etiqueta, k, mae)] antes del estreno + cada corte con su método elegido en validación."""
    out = [("Antes del estreno", 0, mae_mejor_pre(h))]
    for k in CORTES:
        r = post_seleccionado(h, k)
        if r is not None:
            out.append((f"Día {k}", k, float(r["mae"])))
    return out


def canciones_test(h):
    q = PRE[(PRE["horizonte"] == h) & (PRE["modelo"] == MEJOR_PRE[h])] if h != "L" else MET[(MET["horizonte"] == "L")]
    return int(q["canciones_test"].iloc[0]) if len(q) and pd.notna(q["canciones_test"].iloc[0]) else None
