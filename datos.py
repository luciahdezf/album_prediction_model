"""Pulso Musical · carga de los datos preparados y lógica de corte (sin Dash).

Convenciones (las mismas que la matriz post-release de 8-12-2026):
- El día 1 es el día del estreno. El día d cierra al final de la fecha estreno + d - 1.
- El acumulado al día d suma las escuchas de los días 1..d. El día 0 es "antes del estreno".
- Un horizonte h está cerrado en el día d si d >= h. El segundo año (L) son las escuchas de los días 366..730
  (días relativos +365..+729) y se cierra en el día 730.
- La previsión vigente de un horizonte abierto es la generada en el último corte k <= d (0 = pre-release).
Unidad: escuchas registradas en el panel Music4All-Onion / LFM-2b (Last.fm).
"""
from functools import lru_cache
from pathlib import Path
import os

import numpy as np
import pandas as pd

DIR = Path(os.environ.get("PULSO_DATOS", Path(__file__).parent / "datos_app"))
PANEL_INICIO = pd.Timestamp("2005-02-14")
PANEL_FIN = pd.Timestamp("2020-03-20")
CORTE = pd.Timestamp("2017-06-14")
FECHA_DEMO = PANEL_FIN  # reconstrucción histórica al cierre del panel
HORIZONTES = ["1", "7", "30", "180", "365", "L"]
DIAS_H = {"1": 1, "7": 7, "30": 30, "180": 180, "365": 365, "L": 730}
ETIQ_H = {"1": "1 día", "7": "1 semana", "30": "1 mes", "180": "6 meses", "365": "1 año", "L": "Segundo año"}
DIAS_ETIQUETA = [1, 7, 30, 180, 365]

MODELOS = {  # id -> (etiqueta, color). Colores de la demo aprobada + dos nuevos para XGBoost y MLP
    "observado": ("Escuchas observadas", "#10784d"),
    "mediana_global": ("Mediana global", "#61786c"),
    "mediana_artista_nov": ("Mediana por artista (7 y 30 d)", "#137e91"),
    "catboost_ambos": ("CatBoost · artista y canción", "#46638e"),
    "catboost_artista": ("CatBoost · artista", "#846abe"),
    "catboost_cancion": ("CatBoost · canción", "#b04478"),
    "catboost_exposicion": ("CatBoost ajustado por exposición (30 y 365 d)", "#2f8fbf"),
    "xgboost_ambos": ("XGBoost · artista y canción", "#c0841a"),
    "xgboost_artista": ("XGBoost · artista", "#d9a85b"),
    "xgboost_cancion": ("XGBoost · canción", "#8d5a12"),
    "mlp_ambos": ("MLP · artista y canción", "#6b8e23"),
    "mlp_artista": ("MLP · artista", "#9bbb59"),
    "mlp_cancion": ("MLP · canción", "#3e5a13"),
    "post_release": ("Actualización post-release", "#a45a22"),
}
MODELOS_DEFECTO = ["observado", "mediana_global", "catboost_ambos", "xgboost_ambos", "mlp_ambos", "post_release"]

METODOS = {
    "cohorte_todo": "multiplicador de cohorte (todo el histórico)",
    "cohorte_reciente": "multiplicador de cohorte (2 últimos años)",
    "qr_obs_todo": "regresión cuantílica sobre lo observado (todo)",
    "qr_obs_reciente": "regresión cuantílica sobre lo observado (reciente)",
    "qr_tray_todo": "regresión cuantílica sobre la trayectoria (todo)",
    "qr_tray_reciente": "regresión cuantílica sobre la trayectoria (reciente)",
    "qr_restante_todo": "regresión cuantílica de lo restante (todo)",
    "qr_restante_reciente": "regresión cuantílica de lo restante (reciente)",
    "pre_catboost_ambos": "CatBoost pre-release",
    "pre_mediana_global": "mediana global pre-release",
}


def num(x, dec=0):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    s = f"{x:,.{dec}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def fecha_txt(f):
    if f is None or pd.isna(f):
        return "sin fecha"
    meses = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sept", "oct", "nov", "dic"]
    f = pd.Timestamp(f)
    return f"{f.day} {meses[f.month - 1]} {f.year}"


# ------------------------------------------------------------------ carga
CAT = pd.read_parquet(DIR / "catalogo.parquet")
if "busqueda" not in CAT.columns:
    CAT["busqueda"] = (CAT["cancion"].fillna("") + " " + CAT["artista"].fillna("") + " " + CAT["album"].fillna("")) \
        .str.normalize("NFKD").str.encode("ascii", "ignore").str.decode("ascii").str.lower()
CAT["album_key"] = CAT["artista"].fillna("") + "|||" + CAT["album"].fillna("")
CAT = CAT.set_index("id", drop=False)
PRED = pd.read_parquet(DIR / "predicciones.parquet")
for c in ["modelo", "metodo", "horizonte", "estado", "cobertura_horizonte"]:
    # Categóricas con etiquetas de texto: ocupan mucho menos que cadenas sueltas.
    if isinstance(PRED[c].dtype, pd.CategoricalDtype):
        PRED[c] = PRED[c].cat.rename_categories(lambda x: str(x))
    else:
        PRED[c] = PRED[c].astype(str).astype("category")
PRED = PRED.set_index("id").sort_index()
MET = pd.read_parquet(DIR / "metricas.parquet")
try:  # devuelve al sistema la memoria temporal de la lectura de parquet
    import pyarrow as _pa
    _pa.default_memory_pool().release_unused()
except Exception:
    pass
MODELOS_CON_DATOS = [m for m in MODELOS if m == "observado" or m in set(PRED["modelo"].unique())]

if (DIR / "series_diarias.parquet").exists():
    ORIGEN_SERIES = "series_diarias.parquet"
else:
    ORIGEN_SERIES = "series_muestra.parquet"
# Carga ligera para caber en los 512 MB del plan gratuito de Render: la serie se guarda ya ordenada
# con el id como entero (series_compacta.parquet + series_ids.parquet, generados desde series_diarias).
if (DIR / "series_compacta.parquet").exists():
    _T = pd.read_parquet(DIR / "series_compacta.parquet")
    _CODIGO = {str(k): i for i, k in enumerate(pd.read_parquet(DIR / "series_ids.parquet")["id"])}
    _S_IDS = _T["c"].to_numpy(np.int32)
    _S_DIA = _T["dia"].to_numpy(np.int16)
    _S_ESC = _T["escuchas"].to_numpy(np.int32)
    del _T
else:
    _T = pd.read_parquet(DIR / ORIGEN_SERIES)
    _T["id"] = _T["id"].astype(str)
    _T = _T.sort_values(["id", "dia"]).reset_index(drop=True)
    _u = _T["id"].unique()
    _CODIGO = {k: i for i, k in enumerate(_u)}
    _S_IDS = _T["id"].map(_CODIGO).to_numpy(np.int32)
    _S_DIA = _T["dia"].to_numpy(np.int16)
    _S_ESC = _T["escuchas"].to_numpy(np.int32)
    del _T, _u


@lru_cache(maxsize=4096)
def acumulado_serie(cid):
    """Array de 731 posiciones: acumulado exacto al cierre de cada día 0..730, o None si no hay serie."""
    if not bool(CAT.at[cid, "serie_diaria"]):
        return None
    c = _CODIGO.get(str(cid))
    if c is None:
        return None
    i0, i1 = np.searchsorted(_S_IDS, c, "left"), np.searchsorted(_S_IDS, c, "right")
    v = np.zeros(731)
    np.add.at(v, _S_DIA[i0:i1], _S_ESC[i0:i1])
    return np.cumsum(v)


def info_cobertura(row):
    """Devuelve (hay_observaciones, motivo) para la serie de una canción."""
    if pd.isna(row["fecha_estreno"]):
        return False, "Falta la fecha de estreno completa en MusicBrainz (" + str(row["estado_fecha"]) + ")."
    if not row["en_panel"]:
        return False, "La canción no tiene ningún evento en el panel Music4All-Onion/Last.fm."
    if row["fecha_estreno"] < PANEL_INICIO:
        return False, (f"El estreno ({fecha_txt(row['fecha_estreno'])}) es anterior al inicio del panel "
                       f"({fecha_txt(PANEL_INICIO)}): faltan los primeros días y los acumulados no son exactos.")
    return True, ""


def acumulado(cid, d):
    """(valor, exacto, motivo) del acumulado al cierre del día d, sin usar nada posterior a d."""
    row = CAT.loc[cid]
    if d <= 0:
        return 0.0, True, ""
    ok, motivo = info_cobertura(row)
    if not ok:
        return None, False, motivo
    d = min(int(d), 730)
    s = acumulado_serie(cid)
    if s is not None:
        return float(s[d]), True, ""
    if d in DIAS_ETIQUETA and bool(row[f"cobertura_{d}"]):
        return float(row[f"escuchas_{d}"]), True, ""
    if d == 730 and bool(row["cobertura_L"]):
        return float(row["escuchas_365"] + row["escuchas_L"]), True, ""
    previos = [k for k in DIAS_ETIQUETA if k <= d and bool(row[f"cobertura_{k}"])]
    if previos:
        k = previos[-1]
        return None, False, f"Serie diaria no exportada para esta canción: último acumulado exacto, día {k} = {num(row[f'escuchas_{k}'])}."
    return None, False, "Serie diaria no exportada para esta canción."


def observado_horizonte(cid, h, d):
    """Escuchas observadas dentro de la ventana del horizonte h hasta el día d (inclusive)."""
    n = DIAS_H[h]
    hasta = min(d, n)
    if h == "L":
        if d <= 365:
            return 0.0, True, "Ventana del segundo año aún no iniciada."
        a, ea, ma = acumulado(cid, hasta)
        b, eb, mb = acumulado(cid, 365)
        if a is None or b is None:
            return None, False, ma or mb
        return a - b, True, ""
    return acumulado(cid, hasta)


# ------------------------------------------------------------------ estado en la fecha del catálogo
ESTADOS = {
    "seguimiento": "En seguimiento", "historico": "Histórico completo", "abierta_sin_prevision": "Abierta sin previsión",
    "no_estrenada": "No estrenada en la fecha", "sin_fecha": "Sin fecha de estreno", "fuera_panel": "Fuera del panel",
    "cobertura_incompleta": "Cobertura incompleta",
}


@lru_cache(maxsize=16)
def estados_en_fecha(fecha):
    f = pd.Timestamp(fecha)
    edad = (f - CAT["fecha_estreno"]).dt.days + 1
    e = np.select(
        [CAT["fecha_estreno"].isna(), ~CAT["en_panel"], edad < 1, CAT["fecha_estreno"] < PANEL_INICIO,
         (edad >= 730) & CAT["cobertura_L"], edad >= 730, CAT["tiene_prevision"]],
        ["sin_fecha", "fuera_panel", "no_estrenada", "cobertura_incompleta", "historico", "cobertura_incompleta", "seguimiento"],
        "abierta_sin_prevision")
    return pd.DataFrame({"estado": e, "edad": edad}, index=CAT.index)


# ------------------------------------------------------------------ previsiones de una canción
def preds(cid):
    if cid not in PRED.index:
        return PRED.iloc[0:0]
    p = PRED.loc[[cid]]
    return p


def prevision_vigente(p, h, d):
    """Fila de la previsión vigente para h en el día d: último corte <= d. Antes del corte 1, CatBoost (o mediana en L)."""
    ph = p[p["horizonte"] == h]
    post = ph[(ph["modelo"] == "post_release") & (ph["dia_del_modelo"] <= d) & ph["total_previsto"].notna()]
    if len(post):
        return post.sort_values("dia_del_modelo").iloc[-1]
    base = ph[(ph["modelo"] == ("mediana_global" if h == "L" else "catboost_ambos")) & (ph["dia_del_modelo"] == 0)]
    return base.iloc[0] if len(base) else None


def tabla_horizontes(cid, d):
    row = CAT.loc[cid]
    p = preds(cid)
    filas = []
    for h in HORIZONTES:
        n = DIAS_H[h]
        part = row[f"particion_{h}"]
        obs, exacto, motivo = observado_horizonte(cid, h, d)
        cobertura = bool(row[f"cobertura_{h}"])
        if d >= n:
            if not cobertura or obs is None:
                estado = "sin_cobertura"
                nota = motivo or "Ventana sin cobertura en el panel: dato ausente."
                filas.append(dict(h=h, estado=estado, observado=None, pendiente=None, total=None, fuente=nota, particion=part, dia_modelo=None))
            else:
                filas.append(dict(h=h, estado="observado", observado=obs, pendiente=0.0, total=obs, fuente="Horizonte cerrado", particion=part, dia_modelo=None))
            continue
        v = prevision_vigente(p, h, d) if len(p) else None
        if v is None:
            filas.append(dict(h=h, estado="sin_prevision", observado=obs, pendiente=None, total=None,
                              fuente="Sin previsión para esta canción (no pertenece al test de los modelos)" if not len(p) else "Sin previsión para este horizonte",
                              particion=part, dia_modelo=None, nota_obs=motivo))
            continue
        k = int(v["dia_del_modelo"])
        tot = float(v["total_previsto"])
        if obs is not None:
            tot = max(tot, obs)
        fuente = ("Previsión antes del estreno · " + MODELOS[v["modelo"]][0] if k == 0
                  else f"Actualización del día {k} · {METODOS.get(v['metodo'], v['metodo'])}")
        filas.append(dict(h=h, estado="previsto", observado=obs, pendiente=(tot - obs) if obs is not None else None,
                          total=tot, fuente=fuente, particion=part, dia_modelo=k, nota_obs=motivo,
                          no_iniciada=(h == "L" and d <= 365)))
    return filas


def puntos_modelo(p, modelo, hasta_dia):
    """Previsiones discretas de un modelo pre-release: [(día, total, horizonte)]. L se dibuja en el día 730 como 365 + L."""
    q = p[(p["modelo"] == modelo) & (p["dia_del_modelo"] == 0)].set_index("horizonte")["total_previsto"]
    pts = []
    for h in HORIZONTES[:-1]:
        if h in q.index and DIAS_H[h] <= hasta_dia and pd.notna(q[h]):
            pts.append((DIAS_H[h], float(q[h]), h))
    if "L" in q.index and "365" in q.index and hasta_dia >= 730:
        pts.append((730, float(q["365"] + q["L"]), "L"))
    return pts


# ------------------------------------------------------------------ grupos (álbum / artista)
def canciones_grupo(vista, key):
    if vista == "albums":
        return CAT[CAT["album_key"] == key]
    return CAT[CAT["artista"] == key]


@lru_cache(maxsize=2)
def _busqueda_grupo(vista):
    col = "album_key" if vista == "albums" else "artista"
    return CAT.groupby(col, sort=False)["busqueda"].agg(" ".join)


@lru_cache(maxsize=16)
def grupos_en_fecha(vista, fecha):
    est = estados_en_fecha(fecha)["estado"]
    col = "album_key" if vista == "albums" else "artista"
    df = pd.DataFrame({"key": CAT[col].values, "seg": (est == "seguimiento").values, "his": (est == "historico").values,
                       "artista": CAT["artista"].values, "album": CAT["album"].values})
    g = df.groupby("key", sort=False).agg(
        canciones=("seg", "size"), seguimiento=("seg", "sum"), historico=("his", "sum"),
        artista=("artista", "first"), album=("album", "first"))
    g["busqueda"] = _busqueda_grupo(vista).reindex(g.index).values
    g["otras"] = g["canciones"] - g["seguimiento"] - g["historico"]
    return g


def resumen_datos():
    return {
        "catalogo": len(CAT), "con_fecha": int(CAT["fecha_estreno"].notna().sum()),
        "en_panel_con_fecha": int((CAT["fecha_estreno"].notna() & CAT["en_panel"]).sum()),
        "con_serie": int(CAT["serie_diaria"].sum()), "con_prevision": int(CAT["tiene_prevision"].sum()),
        "origen_series": ORIGEN_SERIES,
    }
