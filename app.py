"""Pulso Musical · app Dash con datos reales (DAVD) · rediseño aprobado el 9-12-2026.

Pestañas: Inicio · Canción · Álbum · Artista · Modelos.
Arranque local:   python app.py            -> http://127.0.0.1:8050
Arranque en Colab: abrir_pulso_musical.ipynb (monta Drive y ejecuta la app dentro del notebook).
Los datos se leen de ./datos_app (o de la carpeta de la variable de entorno PULSO_DATOS), generados por
preparar_datos_app.py. La app solo consulta predicciones ya calculadas: no reentrena modelos.
"""
import unicodedata

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate

import datos as D
import logica as L

app = Dash(__name__, title="Pulso Musical", suppress_callback_exceptions=True)
server = app.server
CFG = {"displayModeBar": False}
CFG_EST = {"displayModeBar": False, "staticPlot": True}
FECHA0 = str(D.FECHA_DEMO.date())
PORTADAS = [("#dfc9fa", "#6b5388"), ("#ffd0a8", "#c0503a"), ("#c6e5ff", "#2f5fa8"), ("#ffe0a8", "#c07b1e"),
            ("#bde6d1", "#287062"), ("#e8c0bb", "#924d52")]
num = D.num


def pct(a, b):
    if a is None or b in (None, 0):
        return ""
    v = round((a - b) / b * 100)
    return f"{'+' if v > 0 else '−' if v < 0 else ''}{abs(v)} %"


def veces(a, b):
    if a is None or not b:
        return None
    return f"×{a / b:.1f}".replace(".", ",")


def norm(t):
    return unicodedata.normalize("NFKD", str(t or "")).encode("ascii", "ignore").decode("ascii").lower()


def portada(texto, clase="cover", tam=None):
    a, b = PORTADAS[sum(map(ord, texto or "?")) % len(PORTADAS)]
    st = {"background": f"linear-gradient(140deg,{a},{b})", "color": "#fff"}
    if tam:
        st.update(width=tam, height=tam, fontSize=int(tam * .38), borderRadius=10)
    return html.Div((texto or "?")[:1].upper(), className=clase, style=st)


def kpi(titulo, valor, nota, foco=False, texto=False):
    return html.Div([html.Span(titulo), html.Strong(valor, className="txt" if texto else None), html.Small(nota)],
                    className="card kpi" + (" f" if foco else ""))


def blq(n, txt):
    return html.Span(f"Bloque {n} · {txt}", className="blq")


def estilo_fig(fig, alto=330, x="Días desde el estreno", y=None):
    fig.update_layout(height=alto, margin=dict(l=58, r=16, t=12, b=46), plot_bgcolor="white", paper_bgcolor="white",
                      font=dict(family="system-ui, Segoe UI, sans-serif", size=12, color="#172b24"), showlegend=False,
                      hoverlabel=dict(bgcolor="white"), separators=",.")
    fig.update_xaxes(title=x, gridcolor="#eef3ef", zeroline=False, linecolor="#c9d8cd")
    fig.update_yaxes(title=y, gridcolor="#e3ece5", zeroline=False, rangemode="tozero")
    return fig


def ticks_dias(fig, X):
    if X > 365:
        tv, tt = [30, 180, 365, 545, 730], ["1 mes", "6 meses", "1 año", "1 año y medio", "2 años"]
    else:
        tv, tt = [7, 30, 180, 365], ["1 sem", "1 mes", "6 meses", "1 año"]
    fig.update_xaxes(tickvals=tv, ticktext=tt, range=[-X * .01, X * 1.02], tickangle=0)


# ------------------------------------------------------------------ buscador global
_V = D.CAT[D.CAT["en_panel"] & D.CAT["fecha_estreno"].notna()]
BUSCA_C = pd.DataFrame({"v": "c|" + _V.index, "t": _V["busqueda"],
                        "lab": "♫  " + _V["cancion"].fillna("?") + " · " + _V["artista"].fillna("?") + " (" + _V["fecha_estreno"].dt.year.astype(str) + ")"})
_A = _V.groupby("album_key").agg(album=("album", "first"), artista=("artista", "first"), n=("id", "size"))
BUSCA_A = pd.DataFrame({"v": "a|" + _A.index, "t": [norm(f"{a} {b}") for a, b in zip(_A["album"], _A["artista"])],
                        "lab": "◉  " + _A["album"].fillna("?") + " · álbum de " + _A["artista"].fillna("?") + " (" + _A["n"].astype(str) + " canciones)"})
_R = _V.groupby("artista").size()
BUSCA_R = pd.DataFrame({"v": "r|" + _R.index, "t": [norm(a) for a in _R.index], "lab": "♟  " + _R.index + " · artista (" + _R.astype(str) + " canciones)"})


def etiqueta_valor(v):
    if not v:
        return None
    t, k = v.split("|", 1)
    if t == "c" and k in D.CAT.index:
        r = D.CAT.loc[k]
        return f"♫  {r['cancion']} · {r['artista']}"
    if t == "a":
        a = _A.loc[k] if k in _A.index else None
        return f"◉  {a['album']} · álbum de {a['artista']}" if a is not None else k
    return f"♟  {k}"


def buscar(q, lim=(8, 4, 4)):
    toks = norm(q).split()
    if not toks:
        return []
    out = []
    for df, n in zip([BUSCA_R, BUSCA_A, BUSCA_C], lim[::-1]):
        m = np.ones(len(df), bool)
        for t in toks:
            m &= df["t"].str.contains(t, regex=False).to_numpy()
        hit = df[m]
        exact = hit["t"].str.startswith(toks[0])
        hit = pd.concat([hit[exact], hit[~exact]]).head(n)
        out += [{"label": l, "value": v} for l, v in zip(hit["lab"], hit["v"])]
    return out


# ------------------------------------------------------------------ piezas comunes
def chips(tipo, opciones, sel):
    return [html.Button(t, id={"t": tipo, "d": v}, className="sel" if v == sel else "", n_clicks=0) for t, v in opciones]


def go_btn(texto, vista, key, dia=-1, origen="x", clase="go"):
    return html.Button(texto, id={"t": "go", "v": vista, "k": str(key), "d": int(dia), "o": origen}, className=clase, n_clicks=0)


def hito_fila(f, d, etiqueta=None):
    h = f["h"]
    nombre = etiqueta or ("2.º año (días 366‑730)" if h == "L" else L.ETIQ[h])
    esp = f" · se esperaban {num(f['esperado'])}" if f.get("esperado") is not None else ""
    if f["estado"] == "real":
        txt = ("Cerrado hoy" if D.DIAS_H[h] == d else "Cerrado") + esp
        return html.Div([html.Span("✓", className="dot ok"), html.Div([html.B(nombre), html.Small(txt)]),
                         html.Div([num(f["valor"]), html.Small("real")], className="n")], className="hz")
    if f["estado"] == "sin_dato":
        return html.Div([html.Span("!", className="dot no"), html.Div([html.B(nombre), html.Small("Sin datos en el panel para esta ventana")]),
                         html.Div(["—"], className="n")], className="hz")
    if f["estado"] == "sin_prevision":
        return html.Div([html.Span("○", className="dot wa"), html.Div([html.B(nombre), html.Small("Sin previsión para este hito")]),
                         html.Div(["—"], className="n")], className="hz")
    if f["estado"] == "no_empieza":
        return html.Div([html.Span("○", className="dot wa"), html.Div([html.B(nombre), html.Small("Aún no empieza")]),
                         html.Div([num(f["valor"]), html.Small("previsto")], className="n")], className="hz")
    return html.Div([html.Span("…", className="dot pe"), html.Div([html.B(nombre), html.Small(f"Faltan {f['faltan']} días")]),
                     html.Div([num(f["valor"]), html.Small("previsto")], className="n")], className="hz")


def figura_lineas(real, d, X, pre, post, extra=(), etiqueta_dia=True):
    """real: array acumulado 0..; pre/post: [(día, valor)]; extra: [(pts, color, nombre, ancho, trazo)]."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(range(0, X + 1)), y=[0] * (X + 1), mode="markers", marker=dict(opacity=0, size=10),
                             hoverinfo="none", showlegend=False, name="captura"))
    ymax = [10]
    for pts, col, nombre, w, dash in extra:
        if pts:
            fig.add_trace(go.Scatter(x=[a for a, _ in pts], y=[b for _, b in pts], mode="lines+markers", name=nombre,
                                     line=dict(color=col, width=w, dash=dash), marker=dict(size=7, color=col),
                                     hovertemplate=f"{nombre}<br>Día %{{x}}: %{{y:,.0f}}<extra></extra>"))
            ymax += [b for _, b in pts]
    if pre:
        fig.add_trace(go.Scatter(x=[a for a, _ in pre], y=[b for _, b in pre], mode="lines+markers", name="Antes del estreno",
                                 line=dict(color=L.COLOR["pre"], width=1.8, dash="dash"), marker=dict(size=7, color=L.COLOR["pre"]),
                                 hovertemplate="Previsión antes del estreno<br>Día %{x}: %{y:,.0f}<extra></extra>"))
        ymax += [b for _, b in pre]
        fig.add_annotation(x=pre[-1][0], y=pre[-1][1], text=num(pre[-1][1]), showarrow=False, xanchor="right", yshift=-14,
                           font=dict(color="#7d8c84", size=11))
    if post:
        fig.add_trace(go.Scatter(x=[a for a, _ in post], y=[b for _, b in post], mode="lines+markers", name="Previsión actual",
                                 line=dict(color=L.COLOR["post"], width=2.8, dash="dash"), marker=dict(size=10, symbol="diamond", color=L.COLOR["post"]),
                                 hovertemplate="Previsión actual<br>Día %{x}: %{y:,.0f}<extra></extra>"))
        ymax += [b for _, b in post]
        fig.add_annotation(x=post[-1][0], y=post[-1][1], text=f"<b>{num(post[-1][1])}</b>", showarrow=False, xanchor="right",
                           yshift=14, font=dict(color=L.COLOR["post"], size=12))
    if real is not None and d > 0:
        hasta = min(d, X)
        fig.add_trace(go.Scatter(x=list(range(0, hasta + 1)), y=real[:hasta + 1], mode="lines", name="Real",
                                 line=dict(color=L.COLOR["real"], width=3.5), hovertemplate="Real<br>Día %{x}: %{y:,.0f}<extra></extra>"))
        ymax.append(float(real[hasta]))
    if etiqueta_dia and d <= X:
        fig.add_vline(x=d, line=dict(color=L.COLOR["post"], width=1, dash="dot"))
        fig.add_annotation(x=d, y=1, yref="paper", text=f" Día {d}", showarrow=False, xanchor="left", yanchor="top",
                           font=dict(size=11, color=L.COLOR["post"]))
    estilo_fig(fig)
    ticks_dias(fig, X)
    fig.update_yaxes(range=[0, max(ymax) * 1.1], separatethousands=True)
    fig.update_layout(hovermode="x", clickmode="event")
    return fig


def opciones_dia(maxd):
    base = [("Antes del estreno", 0), ("Día 1", 1), ("1 semana", 7), ("1 mes", 30), ("6 meses", 180), ("1 año", 365)]
    ops = [(t, v) for t, v in base if v <= maxd]
    if maxd not in [v for _, v in ops]:
        ops.append((f"Hoy (día {maxd})", maxd))
    else:
        ops = [(f"{t} · hoy" if v == maxd else t, v) for t, v in ops]
    return ops


def chips_dia(tipo, maxd, d):
    ops = opciones_dia(maxd)
    ops = [(f"{t} (día {v})" if v == d and v > 1 and "día" not in t else t, v) for t, v in ops]
    return chips(tipo, ops, d)


def dia_desde(trig, store_dia, maxd, slider, click):
    tid = ctx.triggered_id
    if isinstance(tid, dict) and tid.get("t") in ("chc", "cha"):
        if not ctx.triggered[0]["value"]:
            raise PreventUpdate
        d = tid["d"]
    elif tid in ("c-sl", "a-sl"):
        if slider is None:
            raise PreventUpdate
        d = int(slider)
    elif tid in ("c-graf", "a-graf") and click:
        pts = click.get("points", [])
        p = next((p for p in pts if p.get("curveNumber") == 0), pts[0] if pts else None)
        if p is None:
            raise PreventUpdate
        d = int(round(float(p["x"])))
    else:
        d = store_dia if store_dia is not None and store_dia >= 0 else maxd
    return max(0, min(int(d), maxd))


def estado_txt(cid, fecha):
    est = D.estados_en_fecha(fecha).at[cid, "estado"]
    e = L.edad(cid, fecha)
    if est == "seguimiento":
        return "En seguimiento" + (" · faltan datos del 2.º año" if e < 730 else "")
    return {"historico": "Histórico · datos completos", "no_estrenada": "Aún no estrenada en esta fecha",
            "abierta_sin_prevision": "Sin previsión (no está en el test)", "cobertura_incompleta": "Cobertura incompleta"}.get(est, est)


def modelos_box(dias_hitos_pre, k, d, quien="canción", errores=True):
    """Recuadro con el mejor modelo de antes y de después del estreno, y su bloque."""
    if all(m is None for m in dias_hitos_pre.values()):
        return [html.Div([html.I(style={"borderColor": L.COLOR["pre"]}), html.Div([
            html.B("Sin previsiones de los modelos"),
            html.Small("Solo las canciones del periodo de test (estrenadas desde el 14 jun 2017 y con datos en el panel) tienen previsión. "
                       "Aquí se muestran solo sus escuchas reales.")])], className="mrow")]
    expo = [L.ETIQ[h] for h, m in dias_hitos_pre.items() if m == "catboost_exposicion"]
    otros = sorted({m for h, m in dias_hitos_pre.items() if m is not None and m not in ("catboost_ambos", "catboost_exposicion") and h != "L"})
    txt = "El mejor en todos los hitos" + (f". En {' y '.join(expo)}, con ajuste por exposición del artista" if expo else "")
    if otros:
        txt += ". Para esta " + quien + " falta alguna previsión de CatBoost y se usa " + ", ".join(L.NOMBRE.get(m, m) for m in otros)
    e_pre = L.mae_mejor_pre("365")
    if errores and e_pre:
        txt += f". Error medio a 1 año: {num(e_pre)} escuchas."
    filas = [html.Div([html.I(style={"borderColor": L.COLOR["pre"]}), html.Div([
        html.B("Antes del estreno · CatBoost"), " ", blq(2, "Artista + canción"), html.Small(txt)])], className="mrow")]
    if k and k > 0:
        r = L.post_seleccionado("365", k)
        e = f" Error medio a 1 año: {num(float(r['mae']))} escuchas." if (errores and r is not None) else ""
        filas.append(html.Div([html.I(style={"borderColor": L.COLOR["post"]}), html.Div([
            html.B(f"Después del estreno · Actualización del día {k}"), " ", blq(5, "Escuchas reales"),
            html.Small(f"{L.metodo_texto(k)} para corregir la previsión." + e)])], className="mrow"))
    elif d == 0:
        filas.append(html.Div([html.I(style={"borderColor": L.COLOR["post"]}), html.Div([
            html.B("Después del estreno"), " ", blq(5, "Escuchas reales"),
            html.Small("La previsión se irá corrigiendo con las escuchas reales a partir del día 1.")])], className="mrow"))
    return filas


# ------------------------------------------------------------------ layout
def nav_btn(i, icono, t, s):
    return html.Button([f"{icono} {t}", html.Small(s)], id=f"nav-{i}", n_clicks=0)


def pagina_inicio():
    ej = []
    for cid in ["vGpzymn8x5JdRIPU", "KJQJ2bjVe7c4ezjz", "G6UYOlRk7emzsV0I"]:
        if cid in D.CAT.index:
            ej.append(cid)
    return html.Div([
        html.Div([html.H1("¿Cuántas veces se va a escuchar una canción?"),
                  html.P("Pulso Musical compara las escuchas reales de cada canción con lo que predijeron los modelos, antes del "
                         "estreno y a medida que llegan los datos."),
                  dcc.Dropdown(id="buscar-inicio", placeholder="🔍  Busca una canción, álbum o artista para empezar…",
                               searchable=True, clearable=True, className="buscador", style={"maxWidth": 780, "color": "#172b24"}),
                  html.Div(f"{num(len(BUSCA_C))} canciones · {num(len(BUSCA_A))} álbumes · {num(len(BUSCA_R))} artistas · "
                           "escuchas de Last.fm entre 2005 y 2020", className="hint")], className="welcome"),
        html.H2("Cómo se usa, en 3 pasos", className="sec"),
        html.Div([
            html.Div([html.Span("1", className="num"), html.Div([html.B("Busca"), html.P("Escribe una canción, un álbum o un artista. No hace falta el nombre exacto.")])], className="card step"),
            html.Div([html.Span("2", className="num"), html.Div([html.B("Elige el momento"), html.P("Antes del estreno, el día 1, una semana, un mes… La app te muestra lo que se sabía ese día.")])], className="card step"),
            html.Div([html.Span("3", className="num"), html.Div([html.B("Compara real y previsto"), html.P("Mira si la canción va por encima o por debajo de lo esperado."),
                      html.Div([html.Span([html.I(style={"borderColor": L.COLOR["real"]}), "Real"]),
                                html.Span([html.I(style={"borderColor": L.COLOR["post"], "borderTopStyle": "dashed"}), "Previsión actual"]),
                                html.Span([html.I(style={"borderColor": L.COLOR["pre"], "borderTopStyle": "dashed"}), "Antes del estreno"])], className="leg")])], className="card step"),
        ], className="steps"),
        html.H2("Empieza con un ejemplo", className="sec"), html.Div(id="inicio-ejemplos", className="exs"),
        html.H2("Qué hay en cada pestaña", className="sec"),
        html.Div([
            html.Button([html.Span("♫", className="ic"), html.Div([html.B("Canción"), html.P("¿Cuántas escuchas tendrá esta canción? Real frente a previsto, día a día.")])], id="tab-cancion", className="card tb", n_clicks=0),
            html.Button([html.Span("◉", className="ic"), html.Div([html.B("Álbum"), html.P("La suma de todas sus canciones y cuál tira más del álbum.")])], id="tab-album", className="card tb", n_clicks=0),
            html.Button([html.Span("♟", className="ic"), html.Div([html.B("Artista"), html.P("Todo su catálogo: qué canciones superan lo esperado y cuáles no.")])], id="tab-artista", className="card tb", n_clicks=0),
            html.Button([html.Span("▥", className="ic"), html.Div([html.B("Modelos"), html.P("Qué modelo acierta más, comparado por bloques de información.")])], id="tab-modelos", className="card tb", n_clicks=0),
        ], className="tabs"),
        html.H2("Lo más importante de los resultados", className="sec"), html.Div(id="inicio-finds", className="finds"),
        html.Details([html.Summary([html.B("Sobre los datos"), " · de dónde salen las escuchas, qué significa cada estado, partición entrenamiento/test"]),
                      html.Ul([
                          html.Li("Escuchas: eventos de Last.fm del panel Music4All-Onion (Moscati et al., 2022, CIKM) y LFM-2b (Schedl et al., 2022, CHIIR), "
                                  "del 14 feb 2005 al 20 mar 2020. El día 1 es el día del estreno (fecha de MusicBrainz)."),
                          html.Li("Estados: «En seguimiento» = estrenada y con previsión, aún sin sus dos primeros años completos; «Histórico» = ya tiene "
                                  "los dos primeros años; «Sin previsión» = no forma parte del test de los modelos."),
                          html.Li("Partición: se entrena con canciones cuyo hito se cerró antes del 14 jun 2017 y se evalúa (test) con las estrenadas desde esa fecha. "
                                  "Solo las canciones de test tienen previsión en la app."),
                          html.Li("Error medio = MAE en escuchas sobre las canciones de test."),
                      ])], className="card"),
    ])


def pagina_cancion():
    return html.Div([
        html.Div(id="c-vacio"),
        html.Div([
            html.Div(id="c-hero", className="hero"),
            html.Div([html.H3("¿En qué momento quieres mirarla?"), html.Div(id="c-chips", className="chips"),
                      html.Div([html.Span("Día 0"), html.Div(dcc.Slider(id="c-sl", min=0, max=1, step=1, value=0, marks=None,
                                                                         tooltip={"placement": "bottom"}, updatemode="mouseup"), className="sl"),
                                html.Span(id="c-sl-txt")], className="slider")], className="card when"),
            html.Div(id="c-kpis", className="kpis"),
            html.Div([
                html.Div([html.H2("Real vs previsto"),
                          html.P("Lo verde ya ha pasado; lo naranja es lo que el modelo espera desde el día elegido. Haz clic en el gráfico para cambiar de día.", className="sub"),
                          dcc.Graph(id="c-graf", config=CFG),
                          html.Div([html.Span([html.I(style={"borderColor": L.COLOR["real"]}), "Real"]),
                                    html.Span([html.I(style={"borderColor": L.COLOR["post"], "borderTopStyle": "dashed"}), "Previsión actual"]),
                                    html.Span([html.I(style={"borderColor": L.COLOR["pre"], "borderTopStyle": "dashed"}), "Previsión antes del estreno"])], className="leg"),
                          html.Div([html.Div(id="c-mods"), html.Div([html.Button("+ Comparar otros modelos", id="c-cmp-btn", className="btn", n_clicks=0),
                                                                     html.Span(id="c-bloques-btn")], className="links")], className="mods")], className="card"),
                html.Div([html.H2("Hitos"), html.P("Cada hito se cierra al llegar a su día.", className="sub"), html.Div(id="c-hitos")], className="card"),
            ], id="c-simple", className="grid"),
            html.Div([
                html.Div([html.Div([html.H2("Comparar modelos"), html.P("Marca o desmarca modelos para verlos en el gráfico. Los marcados con ★ son los que la ficha usa por defecto.", className="sub")]),
                          html.Button("✕ Volver a la vista simple", id="c-cmp-close", className="close", n_clicks=0)], className="cmph"),
                html.Div([dcc.Graph(id="c-cmp-graf", config=CFG, style={"height": "440px"}),
                          html.Div([dcc.Checklist(id="c-cmp-sel", options=[], value=["pre", "xgboost_ambos", "mlp_ambos", "mediana_global", "post_actual"],
                                                  className="mc", inputStyle={"marginTop": "5px"})])], className="cg"),
                html.Div(id="c-cmp-tabla", style={"marginTop": "14px"}),
            ], id="c-cmp", className="card oculto", style={"marginTop": "14px"}),
            html.Details(id="c-tec", className="card"),
        ], id="c-cont"),
    ])


def pagina_album():
    return html.Div([
        html.Div(id="a-vacio"),
        html.Div([
            html.Div(id="a-hero", className="hero"),
            html.Div([html.H3("¿En qué momento quieres mirarlo?"), html.Div(id="a-chips", className="chips"),
                      html.Div([html.Span("Día 0"), html.Div(dcc.Slider(id="a-sl", min=0, max=1, step=1, value=0, marks=None,
                                                                         tooltip={"placement": "bottom"}, updatemode="mouseup"), className="sl"),
                                html.Span(id="a-sl-txt")], className="slider")], className="card when"),
            html.Div(id="a-kpis", className="kpis"),
            html.Div([
                html.Div([html.H2("Real vs previsto del álbum"), html.P("Cada línea es la suma de sus canciones. Haz clic en el gráfico para cambiar de día.", className="sub"),
                          dcc.Graph(id="a-graf", config=CFG),
                          html.Div([html.Span([html.I(style={"borderColor": L.COLOR["real"]}), "Real"]),
                                    html.Span([html.I(style={"borderColor": L.COLOR["post"], "borderTopStyle": "dashed"}), "Previsión actual"]),
                                    html.Span([html.I(style={"borderColor": L.COLOR["pre"], "borderTopStyle": "dashed"}), "Previsión antes del estreno"])], className="leg"),
                          html.Div(id="a-mods", className="mods")], className="card"),
                html.Div([html.H2("Hitos del álbum"), html.P("Suma de sus canciones.", className="sub"), html.Div(id="a-hitos")], className="card"),
            ], className="grid"),
            html.Div([html.H2("Canciones del álbum"), html.P(id="a-tabla-sub", className="sub"), html.Div(id="a-tabla")], className="card", style={"marginTop": "14px"}),
            html.Details(id="a-tec", className="card"),
        ], id="a-cont"),
    ])


def pagina_artista():
    return html.Div([
        html.Div(id="r-vacio"),
        html.Div([
            html.Div(id="r-hero", className="hero"),
            html.Div([html.H3("¿Qué hito quieres comparar?"), html.P("Sus canciones salieron en fechas distintas, así que se comparan todas a la misma edad.", className="sub"),
                      html.Div(id="r-chips", className="chips")], className="card when"),
            html.Div(id="r-kpis", className="kpis"),
            html.Div([
                html.Div([html.H2("¿Acertó el modelo con cada lanzamiento?"), html.P("Media de escuchas por canción en el hito elegido.", className="sub"),
                          dcc.Graph(id="r-bars", config=CFG_EST),
                          html.Div([html.Span([html.I(style={"background": "#c9d3cd"}), "Esperado antes del estreno"]),
                                    html.Span([html.I(style={"background": L.COLOR["real"]}), "Real"])], className="lk"),
                          html.Div(id="r-insight")], className="card"),
                html.Div([html.H2("Canción a canción"), html.P("Cada punto es una canción. Por encima de la diagonal, sonó más de lo esperado.", className="sub"),
                          dcc.Graph(id="r-scat", config=CFG)], className="card"),
            ], className="two"),
            html.Div(id="r-mods", className="card", style={"marginTop": "14px"}),
            html.Div([html.H2("Lanzamientos"), html.P("Del más antiguo al más reciente. Haz clic para abrir el álbum.", className="sub"), html.Div(id="r-tabla")],
                     className="card", style={"marginTop": "14px"}),
            html.Details(id="r-todas", className="card"),
        ], id="r-cont"),
    ])


def pagina_modelos():
    return html.Div([
        html.Div([html.Div([html.H1("¿Qué modelo acierta más?", style={"fontSize": "30px"}),
                            html.P(id="m-intro")])], className="hero"),
        html.Div([html.Div([html.H3("¿Qué hito quieres evaluar?", style={"margin": "0 0 8px"}), html.Div(id="m-chips", className="chips")]),
                  html.Div([html.Button("Todas las canciones de test", id="m-gen", n_clicks=0), html.Button("Una canción por bloques", id="m-can", n_clicks=0)],
                           className="mode")], className="card when", style={"display": "flex", "gap": "14px", "alignItems": "center", "flexWrap": "wrap"}),
        html.Div(id="m-general"),
        html.Div(id="m-cancion"),
    ])


app.layout = html.Div([
    dcc.Store(id="vista", data="inicio"), dcc.Store(id="sel-c", data=None), dcc.Store(id="sel-a", data=None),
    dcc.Store(id="sel-r", data=None), dcc.Store(id="dia-c", data=None), dcc.Store(id="dia-a", data=None),
    dcc.Store(id="hito-r", data="365"), dcc.Store(id="hito-m", data="365"), dcc.Store(id="modo-m", data="general"),
    dcc.Store(id="cmp", data=False),
    html.Aside([html.Div([html.Span("∿", className="logo"), "Pulso Musical"], className="brand"),
                html.Nav([nav_btn("inicio", "⌂", "Inicio", "Qué es y cómo usarla"), nav_btn("cancion", "♫", "Canción", "Real vs previsto"),
                          nav_btn("album", "◉", "Álbum", "Suma de sus canciones"), nav_btn("artista", "♟", "Artista", "Su catálogo"),
                          nav_btn("modelos", "▥", "Modelos", "Qué modelo acierta más")])]),
    html.Main([
        html.Div([dcc.Dropdown(id="buscar", placeholder="🔍  Busca una canción, álbum o artista…", searchable=True, clearable=True,
                               className="buscador"),
                  html.Details([html.Summary(id="fecha-txt"),
                                html.Div([html.P("La app reconstruye lo que se sabía en esta fecha: no usa ninguna escucha posterior. "
                                                 "Por defecto, el cierre del panel."),
                                          dcc.DatePickerSingle(id="fecha", date=FECHA0, min_date_allowed="2005-02-14", max_date_allowed=FECHA0,
                                                               display_format="D MMM YYYY", first_day_of_week=1)], className="datebody")],
                               className="datebtn")], id="topbar", className="top"),
        html.Div(pagina_inicio(), id="p-inicio"), html.Div(pagina_cancion(), id="p-cancion", className="oculto"),
        html.Div(pagina_album(), id="p-album", className="oculto"), html.Div(pagina_artista(), id="p-artista", className="oculto"),
        html.Div(pagina_modelos(), id="p-modelos", className="oculto"),
    ]),
])

VISTAS = ["inicio", "cancion", "album", "artista", "modelos"]


# ------------------------------------------------------------------ navegación
@app.callback(Output("buscar", "options"), Input("buscar", "search_value"), State("buscar", "value"))
def opciones_buscar(q, v):
    ops = buscar(q) if q else []
    if v and v not in [o["value"] for o in ops]:
        ops = [{"label": etiqueta_valor(v), "value": v}] + ops
    return ops


@app.callback(Output("buscar-inicio", "options"), Input("buscar-inicio", "search_value"))
def opciones_buscar_inicio(q):
    return buscar(q) if q else []


@app.callback(
    Output("vista", "data"), Output("sel-c", "data"), Output("sel-a", "data"), Output("sel-r", "data"), Output("modo-m", "data"),
    Output("buscar", "value"), Output("cmp", "data"),
    [Input(f"nav-{v}", "n_clicks") for v in VISTAS] + [Input(f"tab-{v}", "n_clicks") for v in VISTAS[1:]] +
    [Input("buscar", "value"), Input("buscar-inicio", "value"), Input({"t": "go", "v": ALL, "k": ALL, "d": ALL, "o": ALL}, "n_clicks"),
     Input("m-gen", "n_clicks"), Input("m-can", "n_clicks"), Input("c-cmp-btn", "n_clicks"), Input("c-cmp-close", "n_clicks")],
    State("vista", "data"), State("sel-c", "data"), State("sel-a", "data"), State("sel-r", "data"), State("modo-m", "data"), State("cmp", "data"),
    prevent_initial_call=True)
def navegar(*args):
    vista, sc, sa, sr, modo, cmp = args[-6:]
    tid = ctx.triggered_id
    val = ctx.triggered[0]["value"] if ctx.triggered else None
    nada = (no_update,) * 7
    if tid is None:
        raise PreventUpdate
    if isinstance(tid, str) and (tid.startswith("nav-") or tid.startswith("tab-")):
        if not val:
            raise PreventUpdate
        return tid.split("-", 1)[1], no_update, no_update, no_update, no_update, no_update, no_update
    if tid in ("m-gen", "m-can"):
        if not val:
            raise PreventUpdate
        return no_update, no_update, no_update, no_update, "general" if tid == "m-gen" else "cancion", no_update, no_update
    if tid in ("c-cmp-btn", "c-cmp-close"):
        if not val:
            raise PreventUpdate
        return no_update, no_update, no_update, no_update, no_update, no_update, tid == "c-cmp-btn"
    if tid in ("buscar", "buscar-inicio"):
        if not val:
            raise PreventUpdate
        t, k = val.split("|", 1)
        sel = val if tid == "buscar" else val
        if t == "c":
            return "cancion", {"id": k, "dia": -1, "desde": None}, no_update, no_update, no_update, None, False
        if t == "a":
            return "album", no_update, {"key": k, "dia": -1}, no_update, no_update, None, no_update
        return "artista", no_update, no_update, {"nombre": k}, no_update, None, no_update
    if isinstance(tid, dict) and tid.get("t") == "go":
        if not val:
            raise PreventUpdate
        v, k, d, o = tid["v"], tid["k"], tid["d"], tid["o"]
        if v == "cancion":
            desde = (sa or {}).get("key") if o == "alb" else None
            return "cancion", {"id": k, "dia": d, "desde": desde}, no_update, no_update, no_update, no_update, False
        if v == "album":
            return "album", no_update, {"key": k, "dia": d}, no_update, no_update, no_update, no_update
        if v == "artista":
            return "artista", no_update, no_update, {"nombre": k}, no_update, no_update, no_update
        if v == "bloques":
            nuevo = {"id": k, "dia": d, "desde": (sc or {}).get("desde")} if k in D.CAT.index and k != (sc or {}).get("id") else no_update
            return "modelos", nuevo, no_update, no_update, "cancion", no_update, no_update
    return nada


@app.callback([Output(f"p-{v}", "className") for v in VISTAS] + [Output(f"nav-{v}", "className") for v in VISTAS] + [Output("topbar", "className")],
              Input("vista", "data"))
def mostrar(vista):
    return ([None if v == vista else "oculto" for v in VISTAS] + ["on" if v == vista else None for v in VISTAS]
            + ["top oculto" if vista == "inicio" else "top"])


@app.callback(Output("fecha-txt", "children"), Input("fecha", "date"))
def fecha_txt(f):
    return ["Viendo el catálogo a ", html.B(D.fecha_txt(pd.Timestamp(f or FECHA0))), " ▾"]


# ------------------------------------------------------------------ inicio
@app.callback(Output("inicio-ejemplos", "children"), Output("inicio-finds", "children"), Input("vista", "data"))
def render_inicio(_):
    fecha = FECHA0
    cards = []
    for cid in ["vGpzymn8x5JdRIPU", "KJQJ2bjVe7c4ezjz", "G6UYOlRk7emzsV0I"]:
        if cid not in D.CAT.index:
            continue
        r = D.CAT.loc[cid]
        e = min(L.edad(cid, fecha), 730)
        est = D.estados_en_fecha(fecha).at[cid, "estado"]
        s = D.acumulado_serie(cid)
        X = 730 if e > 365 else 365
        fig = go.Figure()
        if s is not None:
            fig.add_trace(go.Scatter(x=list(range(e + 1)), y=s[:e + 1], mode="lines", line=dict(color=L.COLOR["real"], width=2.6)))
        fut = L.puntos_actual(cid, e, X) if est != "historico" else []
        if fut:
            fig.add_trace(go.Scatter(x=[a for a, _ in fut], y=[b for _, b in fut], mode="lines", line=dict(color=L.COLOR["post"], width=2, dash="dash")))
        fig.update_layout(height=70, margin=dict(l=0, r=0, t=4, b=4), plot_bgcolor="white", paper_bgcolor="white", showlegend=False)
        fig.update_xaxes(visible=False, range=[0, X]); fig.update_yaxes(visible=False, rangemode="tozero")
        if est == "historico":
            etq, txt = "Histórico", "Datos completos de sus dos primeros años"
        elif e > 365:
            etq, txt = "En su 2.º año", f"Va por el día {e}: su primer año ya es real"
        else:
            hs = [f for f in L.hitos_cancion(cid, e) if f["estado"] == "real" and f["esperado"]]
            supera = hs and hs[-1]["valor"] > hs[-1]["esperado"]
            etq, txt = "En su 1.er año", f"Va por el día {e}" + (": ya supera lo que se esperaba" if supera else "")
        cards.append(html.Button([html.Div([portada(r["cancion"], "cover", 42), html.Div([html.B(r["cancion"]), html.Small(f"{r['artista']} · {r['fecha_estreno'].year}")]),
                                            html.Span(etq, className="st")], className="exh"),
                                  dcc.Graph(figure=fig, config=CFG_EST, style={"height": "70px"}), html.P(txt), html.Span("Abrir ficha →", className="gol")],
                                 id={"t": "go", "v": "cancion", "k": cid, "d": -1, "o": "ini"}, className="card ex", n_clicks=0))
    pre = L.mae_mejor_pre("365")
    e7 = float(L.post_seleccionado("365", 7)["mae"])
    k_best, e_best = L.mejor_post_global()
    finds = [html.Div([html.Strong("Artista + canción"), html.P(["es la información que mejor predice ", html.B("antes del estreno"), ", con CatBoost, en todos los horizontes."])], className="card fd"),
             html.Div([html.Strong(pct(e7, pre)), html.P(["de error a 1 año al ", html.B("actualizar con la primera semana"), f" de escuchas (de {num(pre)} a {num(e7)} escuchas de error medio)."])], className="card fd"),
             html.Div([html.Strong(pct(e_best, pre)), html.P(["de error a 1 año al ", html.B(f"actualizar con los {k_best} primeros días"), f" (de {num(pre)} a {num(e_best)})."])], className="card fd")]
    return cards, finds


# ------------------------------------------------------------------ canción
@app.callback(Output("dia-c", "data"), Output("c-sl", "value"), Output("c-sl", "max"), Output("c-sl", "disabled"),
              Input("sel-c", "data"), Input("fecha", "date"), Input({"t": "chc", "d": ALL}, "n_clicks"), Input("c-sl", "value"),
              Input("c-graf", "clickData"), State("dia-c", "data"))
def dia_cancion(sel, fecha, _ch, sl, click, actual):
    cid = (sel or {}).get("id")
    if not cid or cid not in D.CAT.index:
        raise PreventUpdate
    fecha = fecha or FECHA0
    maxd = max(0, min(L.edad(cid, fecha), 730))
    previo = (actual or {}).get("dia") if (actual or {}).get("id") == cid and ctx.triggered_id != "sel-c" else sel.get("dia")
    d = dia_desde(None, previo, maxd, sl, click)
    return {"id": cid, "dia": d, "max": maxd, "fecha": fecha}, d, max(maxd, 1), maxd == 0


def tabla_comparacion(cid, d, sel, filas_modelos):
    p = D.preds(cid)
    hs = ["1", "7", "30", "180", "365", "L"]
    head = html.Thead(html.Tr([html.Th("Modelo", className="l")] + [html.Th(L.ETIQ[h]) for h in hs]))
    reales = {h: (L.real_hito(cid, h) if d >= D.DIAS_H[h] else None) for h in hs}
    rows = [html.Tr([html.Th([html.Span(className="sw", style={"background": L.COLOR["real"]}), "Real"], className="l")] +
                    [html.Td(num(reales[h]) if reales[h] is not None else "—") for h in hs], className="real")]
    for key, nombre, col, valores in filas_modelos:
        if key not in sel:
            continue
        celdas = []
        for h in hs:
            v = valores.get(h)
            if v is None:
                celdas.append(html.Td("—"))
                continue
            err = None
            if reales[h]:
                e = round((v - reales[h]) / reales[h] * 100)
                err = html.Span(f"{'+' if e > 0 else '−' if e < 0 else ''}{abs(e)} %", className="err " + ("g" if abs(e) < 20 else "b"))
            celdas.append(html.Td([num(v), err]))
        rows.append(html.Tr([html.Th([html.Span(className="sw", style={"background": col}), nombre], className="l")] + celdas))
    return [html.H2(f"¿Qué predijo cada modelo para {D.CAT.at[cid, 'cancion']}?"),
            html.P("Escuchas acumuladas en cada hito. Debajo, cuánto se equivocó cada modelo en los hitos que ya se han cerrado (verde si el error es menor del 20 %).", className="sub"),
            html.Table([head, html.Tbody(rows)]),
            html.Div(["💡 Una sola canción puede engañar. Para saber qué modelo acierta más en general, mira la pestaña ", html.B("Modelos"), "."], className="note")]


@app.callback(
    Output("c-vacio", "children"), Output("c-cont", "className"), Output("c-hero", "children"), Output("c-chips", "children"),
    Output("c-sl-txt", "children"), Output("c-kpis", "children"), Output("c-graf", "figure"), Output("c-hitos", "children"),
    Output("c-mods", "children"), Output("c-bloques-btn", "children"), Output("c-simple", "className"), Output("c-cmp", "className"),
    Output("c-cmp-graf", "figure"), Output("c-cmp-sel", "options"), Output("c-cmp-tabla", "children"), Output("c-tec", "children"),
    Input("dia-c", "data"), Input("cmp", "data"), Input("c-cmp-sel", "value"), State("sel-c", "data"))
def render_cancion(dc, cmp, sel_cmp, selc):
    if not dc:
        vac = html.Div([html.B("Elige una canción"), "Usa el buscador de arriba o vuelve a Inicio para abrir un ejemplo."], className="card vacio")
        return (vac, "oculto") + (no_update,) * 14
    cid, d, maxd, fecha = dc["id"], dc["dia"], dc["max"], dc["fecha"]
    r = D.CAT.loc[cid]
    p = D.preds(cid)
    hitos = L.hitos_cancion(cid, d)
    H = {f["h"]: f for f in hitos}
    desde = (selc or {}).get("desde")
    vuelta = []
    if desde:
        _, princ, _ = L.album(desde)
        vuelta = [go_btn(f"← Volver a {D.CAT.loc[princ.index[0], 'album'] if len(princ) else 'el álbum'}", "album", desde, d, "vuelta", "vuelta")]
    album_link = go_btn(f"álbum {r['album']}", "album", r["album_key"], d, "ficha", "vuelta") if pd.notna(r["album"]) else ""
    hero = [portada(r["cancion"]), html.Div(vuelta + [html.H1(r["cancion"]),
                                                     html.P([go_btn(r["artista"], "artista", r["artista"], -1, "ficha", "vuelta"), " · ", album_link,
                                                             f" · estrenada el {D.fecha_txt(r['fecha_estreno'])}"],
                                                            style={"display": "flex", "gap": "6px", "alignItems": "baseline", "flexWrap": "wrap"})]),
            html.Span(estado_txt(cid, fecha), className="pill")]
    fecha_d = r["fecha_estreno"] + pd.Timedelta(days=max(d, 1) - 1)
    sl_txt = [f"Día {maxd} · ", html.B(f"día {d} = {D.fecha_txt(fecha_d)}" if d > 0 else "antes del estreno")]
    real_d, _, _ = D.acumulado(cid, d)
    # KPIs
    if d < 365:
        v365, k, _ = L.prev_actual(p, "365", d)
        pre365 = H["365"]["esperado"]
        nota2 = (f"Actualizada el día {k} · antes del estreno se esperaban {num(pre365)} ({pct(v365, pre365)})" if k
                 else "Previsión antes del estreno (mejor modelo)")
        k1 = kpi(f"Escuchas hasta el día {d}" if d else "Escuchas hasta ahora", num(real_d or 0),
                 "Real, registrado en Last.fm" if d else "Aún no se ha estrenado", foco=True)
        k2 = kpi("Previsión para el primer año", num(H["365"]["valor"]), nota2)
        k3 = kpi("Escuchas que faltan por llegar", num(max(0, (H["365"]["valor"] or 0) - (real_d or 0))) if H["365"]["valor"] else "—", "Hasta cumplir 1 año (día 365)")
    else:
        f1, fl = H["365"], H["L"]
        k1 = kpi(f"Escuchas hasta el día {d}", num(real_d), "Real, registrado en Last.fm", foco=True)
        k2 = kpi("Escuchas en su primer año", num(f1["valor"]), f"Real · antes del estreno se esperaban {num(f1['esperado'])} ({pct(f1['valor'], f1['esperado'])})")
        if fl["estado"] == "real":
            k3 = kpi("Escuchas en su 2.º año", num(fl["valor"]), f"Real · se esperaban {num(fl['esperado'])}")
        else:
            k3 = kpi("Previsión para el 2.º año", num(fl["valor"]), (f"Actualizada el día {fl['k']} · " if fl.get("k") else "") + "días 366 a 730")
    X = 730 if d > 365 else 365
    serie = D.acumulado_serie(cid)
    fig = figura_lineas(serie, d, X, L.puntos_pre(p, None, X), L.puntos_actual(cid, d, X))
    mods = modelos_box({h: H[h]["modelo_pre"] for h in L.HITOS}, max([f.get("k") or 0 for f in hitos if f["estado"] in ("previsto", "no_empieza")] or [0]), d)
    bloques = go_btn("Ver esta canción por bloques →", "bloques", cid, d, "ficha", "btn")
    # comparación
    act = {1: None}
    ks = sorted({k for h in L.HITOS for k in L.actualizaciones(p, h) if k <= d})
    k_act = ks[-1] if ks else 0
    filas_m = [("pre", "Mejor antes del estreno", L.COLOR["pre"], {h: L.prev_pre(p, h)[0] for h in L.HITOS})]
    for m in ["xgboost_ambos", "mlp_ambos", "mediana_global", "mediana_artista_nov"]:
        filas_m.append((m, L.NOMBRE[m], L.COLOR[m.split("_")[0] if m.startswith(("xgb", "mlp")) else m],
                        {h: L._val(p, m, h) for h in L.HITOS}))
    for i, k in enumerate(reversed(ks)):
        vals = {h: L.actualizaciones(p, h).get(k) for h in L.HITOS}
        filas_m.append(("post_actual" if i == 0 else f"post_{k}", f"Actualización del día {k}" + (" (actual)" if i == 0 else ""),
                        L.COLOR["post"] if i == 0 else L.COLOR_POST_ANTERIOR[min(i - 1, 3)], vals))
    notas = {"pre": ("Mejor modelo antes del estreno", True, "CatBoost; con ajuste por exposición en 1 mes y 1 año"),
             "xgboost_ambos": ("XGBoost", False, "Árboles de decisión, como CatBoost"), "mlp_ambos": ("Red neuronal (MLP)", False, ""),
             "mediana_global": ("Lo típico: mediana de todas las canciones", False, "Sirve como punto de partida"),
             "mediana_artista_nov": ("Lo típico del artista", False, "Solo 1 semana y 1 mes")}
    opts = []
    for key, nombre, col, vals in filas_m:
        disp = any(v is not None for v in vals.values())
        tit, star, nota = notas.get(key, (nombre, key == "post_actual", L.metodo_texto(int(key.split("_")[1])) if key.startswith("post_") and key != "post_actual" else L.metodo_texto(k_act)))
        grupo = "Después del estreno" if key.startswith("post") else "Antes del estreno"
        opts.append({"label": html.Span([html.Span(className="lin", style={"borderColor": col}), html.Span([
            html.Small(grupo, style={"textTransform": "uppercase", "letterSpacing": ".05em"}), html.B(tit),
            html.Em("★ recomendado") if star else None, html.Small(nota if disp else "Sin previsión para esta canción")])],
            style={"display": "flex", "gap": "9px"}), "value": key, "disabled": not disp})
    sel = sel_cmp or []
    extra = []
    for key, nombre, col, vals in filas_m:
        if key not in sel or key in ("pre", "post_actual"):
            continue
        if key.startswith("post_"):
            extra.append((L.puntos_actual(cid, d, X, k_fijo=int(key.split("_")[1])), col, nombre, 1.8, "dash"))
        else:
            extra.append((L.puntos_pre(p, key, X), col, nombre, 1.8, "dot"))
    fig_cmp = figura_lineas(serie, d, X, L.puntos_pre(p, None, X) if "pre" in sel else [],
                            L.puntos_actual(cid, d, X) if "post_actual" in sel else [], extra)
    fig_cmp.update_layout(height=440)
    tabla = tabla_comparacion(cid, d, sel, filas_m)
    tec = [html.Summary([html.B("Detalles técnicos"), " · método de cada previsión, partición entrenamiento/test, cobertura de datos"]),
           html.Ul([html.Li(f"{L.ETIQ[f['h']]}: " + (f"real ({'con cobertura' if f['valor'] is not None else 'sin cobertura'})" if f["estado"] == "real"
                                                    else f"previsión de {'la actualización del día ' + str(f['k']) if f.get('k') else L.NOMBRE.get(f.get('modelo'), f.get('modelo'))}")
                            + f" · antes del estreno: {L.NOMBRE.get(f['modelo_pre'], f['modelo_pre'])} · partición {r['particion_' + f['h']]}") for f in hitos]
                   + [html.Li("Día 1 = día del estreno. El acumulado del día d suma los días 1 a d; nunca se usa una escucha posterior al día elegido."),
                      html.Li("Error medio (MAE) de cada modelo: pestaña Modelos.")])]
    return (None, None, hero, chips_dia("chc", maxd, d), sl_txt, [k1, k2, k3], fig, [hito_fila(f, d) for f in hitos], mods, bloques,
            "grid oculto" if cmp else "grid", "card" if cmp else "card oculto", fig_cmp, opts, tabla, tec)


# ------------------------------------------------------------------ álbum
@app.callback(Output("dia-a", "data"), Output("a-sl", "value"), Output("a-sl", "max"), Output("a-sl", "disabled"),
              Input("sel-a", "data"), Input("fecha", "date"), Input({"t": "cha", "d": ALL}, "n_clicks"), Input("a-sl", "value"),
              Input("a-graf", "clickData"), State("dia-a", "data"))
def dia_album(sel, fecha, _ch, sl, click, actual):
    key = (sel or {}).get("key")
    if not key:
        raise PreventUpdate
    f, princ, _ = L.album(key)
    if f is None:
        return {"key": key, "dia": 0, "max": 0, "fecha": fecha or FECHA0, "vacio": True}, 0, 1, True
    fecha = fecha or FECHA0
    maxd = max(0, min(int((pd.Timestamp(fecha) - f).days + 1), 730))
    previo = (actual or {}).get("dia") if (actual or {}).get("key") == key and ctx.triggered_id != "sel-a" else sel.get("dia")
    d = dia_desde(None, previo, maxd, sl, click)
    return {"key": key, "dia": d, "max": maxd, "fecha": fecha}, d, max(maxd, 1), maxd == 0


@app.callback(
    Output("a-vacio", "children"), Output("a-cont", "className"), Output("a-hero", "children"), Output("a-chips", "children"),
    Output("a-sl-txt", "children"), Output("a-kpis", "children"), Output("a-graf", "figure"), Output("a-hitos", "children"),
    Output("a-mods", "children"), Output("a-tabla-sub", "children"), Output("a-tabla", "children"), Output("a-tec", "children"),
    Input("dia-a", "data"))
def render_album(da):
    if not da or da.get("vacio"):
        vac = html.Div([html.B("Elige un álbum"), "Usa el buscador de arriba: escribe el nombre del álbum o del artista."], className="card vacio")
        return (vac, "oculto") + (no_update,) * 10
    key, d, maxd, fecha = da["key"], da["dia"], da["max"], da["fecha"]
    R = L.album_resumen(key, d)
    princ = D.CAT.loc[R["ids"]]
    nombre, artista = princ["album"].iloc[0], princ["artista"].iloc[0]
    H = {f["h"]: f for f in R["hitos"]}
    n, nprev = len(R["ids"]), len(R["con_prev"])
    est = "En seguimiento" + (" · faltan datos del 2.º año" if maxd < 730 else "") if nprev else "Sin previsión"
    if maxd >= 730:
        est = "Histórico · datos completos"
    hero = [portada(nombre), html.Div([html.H1(nombre), html.P([f"Álbum de ", go_btn(artista, "artista", artista, -1, "alb", "vuelta"),
                                                               f" · estrenado el {D.fecha_txt(R['fecha'])} · {n} canciones" + (f", {nprev} con previsión" if nprev != n else " con previsión")],
                                                              style={"display": "flex", "gap": "6px", "alignItems": "baseline", "flexWrap": "wrap"})]),
            html.Span(est, className="pill")]
    fecha_d = R["fecha"] + pd.Timedelta(days=max(d, 1) - 1)
    sl_txt = [f"Día {maxd} · ", html.B(f"día {d} = {D.fecha_txt(fecha_d)}" if d > 0 else "antes del estreno")]
    real_d = float(R["real"][min(d, 730)])
    top = R["canciones"][0] if R["canciones"] and d > 0 else None
    if d < 365:
        f1 = H["365"]
        k = f1.get("k") or 0
        k2 = kpi("Previsión del álbum para el primer año", num(f1["valor"]),
                 (f"Actualizada el día {k} · antes del estreno se esperaban {num(f1['esperado'])} ({pct(f1['valor'], f1['esperado'])})" if k
                  else "Previsión antes del estreno (suma del mejor modelo de cada canción)"))
    else:
        f1 = H["365"]
        k2 = kpi("Escuchas del álbum en su primer año", num(f1["valor"]), f"Real · antes del estreno se esperaban {num(f1['esperado'])} ({pct(f1['valor'], f1['esperado'])})")
    if top and real_d and top["real"] is not None:
        esp, hh = top["esperado_dia"]
        k3 = kpi("Canción que más tira del álbum", top["cancion"], f"{round(top['real'] / real_d * 100)} % de las escuchas"
                 + (f" · {veces(top['real'], esp)} lo esperado antes del estreno" if esp else ""), texto=True)
    else:
        k3 = kpi("Canciones del álbum", str(n), f"{nprev} con previsión de los modelos")
    k1 = kpi(f"Escuchas del álbum hasta el día {d}" if d else "Escuchas del álbum", num(real_d), f"Suma real de sus {n} canciones", foco=True)
    X = 730 if d > 365 else 365
    pre_pts = [(0, 0.0)] + [(D.DIAS_H[h], H[h]["esperado"]) for h in L.HITOS[:-1] if H[h]["esperado"] is not None]
    if X > 365 and H["L"]["esperado"] is not None and H["365"]["esperado"] is not None:
        pre_pts.append((730, H["365"]["esperado"] + H["L"]["esperado"]))
    post_pts = []
    if d > 0 and nprev:
        post_pts = [(d, real_d)] + [(D.DIAS_H[h], H[h]["valor"]) for h in L.HITOS[:-1] if D.DIAS_H[h] > d and H[h]["valor"] is not None]
        if X > 365 and H["L"]["estado"] in ("previsto", "no_empieza") and H["L"]["valor"] is not None:
            base365 = H["365"]["valor"]
            if base365 is not None:
                post_pts.append((730, base365 + H["L"]["valor"]))
        if len(post_pts) == 1:
            post_pts = []
    fig = figura_lineas(R["real"], d, X, pre_pts, post_pts)
    k_max = max([f.get("k") or 0 for f in R["hitos"] if f["estado"] in ("previsto", "no_empieza")] or [0])
    pre_m = {}
    for h in L.HITOS:
        ms = {L.prev_pre(D.preds(c), h)[1] for c in R["con_prev"]} - {None}
        pre_m[h] = None if not R["con_prev"] else (L.MEJOR_PRE[h] if L.MEJOR_PRE[h] in ms or not ms else sorted(ms)[0])
    mods = modelos_box(pre_m, k_max, d, "álbum", errores=False)
    if nprev:
        mods[0].children[1].children[-1].children = "Suma de la previsión de cada canción. " + mods[0].children[1].children[-1].children
    if R["canciones"]:
        mods += [html.Div([go_btn(f"Ver por bloques su canción más escuchada ({R['canciones'][0]['cancion']}) →", "bloques", R["canciones"][0]["id"], d, "alb", "btn")], className="links")]
    # tabla de canciones
    filas = []
    hh_txt = next((c["esperado_dia"][1] for c in R["canciones"] if c["esperado_dia"][1]), None)
    maxreal = max([c["real"] or 0 for c in R["canciones"]] + [1])
    for i, c in enumerate(R["canciones"]):
        esp, _ = c["esperado_dia"]
        vx = veces(c["real"], esp)
        filas.append(html.Tr([html.Td(str(i + 1), className="rk"), html.Th(c["cancion"]),
                              html.Td(html.Div(html.I(style={"width": f"{(c['real'] or 0) / maxreal * 100:.0f}%"}), className="bar")),
                              html.Td(num(c["real"]), className="b"), html.Td(num(esp) if esp is not None else "—"),
                              html.Td(html.Span(vx, className="up" if (c["real"] or 0) >= (esp or 0) else "down") if vx else "—"),
                              html.Td(num(c["prev_1a"]) if c["prev_1a"] is not None else "—"),
                              html.Td(f"{round((c['real'] or 0) / real_d * 100)} %" if real_d else "—"),
                              html.Td(go_btn("Ver →", "cancion", c["id"], d, "alb"))]))
    head = html.Thead(html.Tr([html.Th(""), html.Th("Canción", className="l"), html.Th(""), html.Th(f"Escuchas hasta el día {d}"),
                               html.Th(f"Se esperaban a {L.ETIQ[hh_txt]}" if hh_txt else "Se esperaban"), html.Th("Real / esperado"),
                               html.Th("1 año (previsión actual)" if d < 365 else "1 año (real)"), html.Th("% del álbum"), html.Th("")]))
    tabla = [html.Table([head, html.Tbody(filas)])]
    if len(R["aparte"]):
        nombres = ", ".join(R["aparte"]["cancion"].astype(str).head(6))
        tabla.append(html.Div(f"ℹ️ {nombres} también {'está' if len(R['aparte']) == 1 else 'están'} en el álbum, pero salió en otra fecha "
                              "(por ejemplo, como single) y no se suma aquí. Se puede abrir en su propia ficha.", className="note"))
    sub = f"Ordenadas por escuchas hasta el día {d}. Haz clic en «Ver» para abrir la ficha de la canción en el mismo día."
    tec = [html.Summary([html.B("Detalles técnicos"), " · cómo se suman las canciones, qué canciones entran, cobertura de datos"]),
           html.Ul([html.Li("Entran las canciones del álbum que están en el panel y se estrenaron el mismo día que el álbum."),
                    html.Li("Cada línea y cada hito es la suma de las canciones; las previsiones solo suman las canciones con previsión (las del periodo de test)."),
                    html.Li("La previsión actual de cada canción es la actualización del último día de corte ≤ día elegido.")])]
    return (None, None, hero, chips_dia("cha", maxd, d), sl_txt, [k1, k2, k3], fig, [hito_fila(f, d) for f in R["hitos"]], mods, sub, tabla, tec)


# ------------------------------------------------------------------ artista
@app.callback(Output("hito-r", "data"), Input({"t": "chr", "d": ALL}, "n_clicks"), prevent_initial_call=True)
def hito_artista(_):
    if not ctx.triggered or not ctx.triggered[0]["value"]:
        raise PreventUpdate
    return ctx.triggered_id["d"]


@app.callback(
    Output("r-vacio", "children"), Output("r-cont", "className"), Output("r-hero", "children"), Output("r-chips", "children"),
    Output("r-kpis", "children"), Output("r-bars", "figure"), Output("r-insight", "children"), Output("r-scat", "figure"),
    Output("r-mods", "children"), Output("r-tabla", "children"), Output("r-todas", "children"),
    Input("sel-r", "data"), Input("hito-r", "data"), Input("fecha", "date"))
def render_artista(sr, h, fecha):
    nombre = (sr or {}).get("nombre")
    fecha = fecha or FECHA0
    R = L.artista_resumen(nombre, h, fecha) if nombre else None
    if R is None:
        vac = html.Div([html.B("Elige un artista"), "Usa el buscador de arriba: escribe el nombre del artista."], className="card vacio")
        return (vac, "oculto") + (no_update,) * 9
    df, comp, lan = R["df"], R["comp"], R["lan"]
    y0, y1 = df["fecha"].min().year, df["fecha"].max().year
    n_prev = int(sum(len(D.preds(c)) > 0 for c in df["id"]))
    hero = [portada(nombre), html.Div([html.H1(nombre), html.P(f"{len(df)} canciones en {R['n_lan']} lanzamientos ({y0}–{y1}) · {n_prev} con previsión")]),
            html.Span(f"Su último lanzamiento: {D.fecha_txt(df['fecha'].max()).split(' ', 1)[1]}", className="pill")]
    ch = chips("chr", [(L.ETIQ[x], x) for x in L.HITOS], h)
    total = df["real"].sum(min_count=1)
    n_real = int(df["real"].notna().sum())
    etq = L.ETIQ[h]
    k1 = kpi({"1": "Escuchas en el día del estreno", "7": "Escuchas en la primera semana", "30": "Escuchas en el primer mes", "180": "Escuchas en los 6 primeros meses",
              "365": "Escuchas en el primer año", "L": "Escuchas en el 2.º año"}[h] + " de cada canción",
             num(total), f"Suma de sus {n_real} canciones con el hito cerrado", foco=True)
    if len(comp):
        sup = int((comp["real"] > comp["esperado"]).sum())
        k2 = kpi("Canciones que superaron lo esperado", f"{sup} de {len(comp)}",
                 f"Real {veces(comp['real'].sum(), comp['esperado'].sum())} lo esperado antes del estreno ({num(comp['real'].sum())} frente a {num(comp['esperado'].sum())})")
    else:
        k2 = kpi("Canciones que superaron lo esperado", "—", "Ninguna canción con previsión tiene este hito cerrado")
    if n_real:
        b = df.loc[df["real"].idxmax()]
        k3 = kpi("Su canción con más escuchas", b["cancion"], f"{num(b['real'])} escuchas en {etq}" + (f" · {veces(b['real'], b['esperado'])} lo esperado" if pd.notna(b["esperado"]) else ""), texto=True)
    else:
        k3 = kpi("Su canción con más escuchas", "—", "Ningún hito cerrado en esta fecha")
    # barras por lanzamiento
    lc = lan.dropna(subset=["esp"])
    fig = go.Figure()
    if len(lc):
        xs = [f"{a}<br><span style='color:#52665e'>{D.fecha_txt(f).split(' ', 1)[1]}</span>" for a, f in zip(lc["album"], lc["fecha"])]
        fig.add_trace(go.Bar(x=xs, y=lc["esp"] / lc["n_c"], marker_color="#c9d3cd", name="Esperado", hovertemplate="Esperado: %{y:,.0f}<extra></extra>"))
        fig.add_trace(go.Bar(x=xs, y=lc["real_c"] / lc["n_c"], marker_color=L.COLOR["real"], name="Real",
                             text=[veces(a, b) for a, b in zip(lc["real_c"], lc["esp"])], textposition="outside", textfont=dict(color="#166441", size=12),
                             hovertemplate="Real: %{y:,.0f}<extra></extra>"))
    estilo_fig(fig, 320, x=None)
    fig.update_layout(barmode="group", bargap=.25, margin=dict(l=50, r=10, t=20, b=60))
    fig.update_yaxes(separatethousands=True)
    insight = None
    if len(lc) >= 2:
        a, b = lc.iloc[0], lc.iloc[-1]
        ea, eb = a["esp"] / a["n_c"], b["esp"] / b["n_c"]
        porque = (", porque las variables del artista ya recogen su éxito anterior" if eb > ea * 1.2 else "")
        insight = html.Div(["💡 Lo esperado por canción pasa de ", html.B(num(ea)), f" en {a['album']} (su primer lanzamiento con previsión) a ",
                            html.B(num(eb)), f" en {b['album']}{porque}. Lo real pasa de ", html.B(veces(a["real_c"], a["esp"])),
                            " a ", html.B(veces(b["real_c"], b["esp"])), " lo esperado."], className="insight")
    # dispersión
    sc = go.Figure()
    if len(comp):
        m = max(comp["real"].max(), comp["esperado"].max()) * 1.1
        sc.add_trace(go.Scatter(x=[0, m, 0], y=[0, m, m], fill="toself", fillcolor="#eef8ee", line=dict(width=0), hoverinfo="skip"))
        sc.add_trace(go.Scatter(x=[0, m], y=[0, m], mode="lines", line=dict(color="#7d8c84", dash="dash", width=1), hoverinfo="skip"))
        sc.add_trace(go.Scatter(x=comp["esperado"], y=comp["real"], mode="markers", marker=dict(size=10, color=L.COLOR["real"], opacity=.85, line=dict(color="white", width=1)),
                                text=comp["cancion"] + " · " + comp["album"].astype(str), customdata=comp["id"],
                                hovertemplate="%{text}<br>Esperado: %{x:,.0f}<br>Real: %{y:,.0f}<extra></extra>"))
        top = comp.assign(r=comp["real"] / comp["esperado"]).sort_values("r")
        for _, t in pd.concat([top.tail(2), top.head(1)]).iterrows():
            sc.add_annotation(x=t["esperado"], y=t["real"], text=t["cancion"], showarrow=False, xanchor="left", xshift=8, font=dict(size=11))
        sc.add_annotation(x=m * .05, y=m * .95, text="<b>Por encima de lo esperado</b>", showarrow=False, xanchor="left", font=dict(color="#166441"))
        sc.update_xaxes(range=[0, m]); sc.update_yaxes(range=[0, m])
    estilo_fig(sc, 340, x=f"Escuchas esperadas antes del estreno ({etq})", y="Reales")
    sc.update_xaxes(separatethousands=True); sc.update_yaxes(separatethousands=True)
    pre_m = L.MEJOR_PRE[h]
    mods = html.Div([html.I(style={"borderColor": L.COLOR["pre"]}), html.Div([html.B("Lo esperado viene de · " + ("CatBoost" if pre_m.startswith("catboost") else L.NOMBRE[pre_m])), " ",
                                                                             blq(2, "Artista + canción") if pre_m.startswith("catboost") else blq(4, "Referencias"),
                                                                             html.Small("El mejor modelo antes del estreno" + (", con ajuste por exposición." if pre_m == "catboost_exposicion" else "."))]),
                     (go_btn(f"Ver por bloques su canción más escuchada ({df.loc[df['real'].idxmax(), 'cancion']}) →", "bloques", df.loc[df["real"].idxmax(), "id"], -1, "art", "btn") if n_real else None)], className="mrow", style={"alignItems": "center"})
    filas = []
    for k, x in lan.iterrows():
        con = pd.notna(x["esp"])
        filas.append(html.Tr([html.Th(x["album"]), html.Td(D.fecha_txt(x["fecha"]).split(" ", 1)[1]), html.Td(str(int(x["n"]))),
                              html.Td(num(x["real"]) if pd.notna(x["real"]) else "—", className="b"), html.Td(num(x["esp"]) if con else "—"),
                              html.Td(html.Span(veces(x["real_c"], x["esp"]), className="up" if x["real_c"] >= x["esp"] else "down") if con else
                                      html.Small("sin previsión: anterior al periodo de test" if x["fecha"] < D.CORTE else "sin previsión")),
                              html.Td(go_btn("Ver álbum →", "album", k, -1, "art"))]))
    tabla = html.Table([html.Thead(html.Tr([html.Th("Lanzamiento", className="l"), html.Th("Fecha"), html.Th("Canciones"), html.Th(f"Escuchas {etq}"),
                                            html.Th("Esperadas"), html.Th("Real / esperado"), html.Th("")])), html.Tbody(filas)])
    todas = [html.Summary([html.B(f"Todas sus canciones ({len(df)})"), " · lista completa con escuchas, previsión y enlace a cada ficha"]),
             html.Table([html.Thead(html.Tr([html.Th("Canción", className="l"), html.Th("Lanzamiento", className="l"), html.Th(f"Escuchas {etq}"), html.Th("Esperadas"), html.Th("")])),
                         html.Tbody([html.Tr([html.Th(x["cancion"]), html.Td(x["album"], className="l"), html.Td(num(x["real"]) if pd.notna(x["real"]) else "—"),
                                              html.Td(num(x["esperado"]) if pd.notna(x["esperado"]) else "—"), html.Td(go_btn("Ver →", "cancion", x["id"], -1, "art"))])
                                     for _, x in df.sort_values("real", ascending=False).iterrows()])])]
    return None, None, hero, ch, [k1, k2, k3], fig, insight, sc, mods, tabla, todas


# ------------------------------------------------------------------ modelos
@app.callback(Output("hito-m", "data"), Input({"t": "chm", "d": ALL}, "n_clicks"), prevent_initial_call=True)
def hito_modelos(_):
    if not ctx.triggered or not ctx.triggered[0]["value"]:
        raise PreventUpdate
    return ctx.triggered_id["d"]


def color_mae(v, lo, hi):
    t = 0 if hi == lo else max(0, min(1, (v - lo) / (hi - lo)))
    a, b = (16, 120, 77), (244, 248, 245)
    w = (1 - t) * .35
    return "rgb(%d,%d,%d)" % tuple(int(a[i] * w + b[i] * (1 - w)) for i in range(3))


def modelos_general(h):
    etq = L.ETIQ[h]
    out = []
    pre_m, pre_e = L.MEJOR_PRE[h], L.mae_mejor_pre(h)
    cortes = L.errores_por_corte(h)
    post = [c for c in cortes if c[1] > 0]
    best_post = min(post, key=lambda c: c[2]) if post else None
    sem = next((c for c in post if c[1] == 7), None)
    nombre_pre = {"catboost_exposicion": "CatBoost + exposición", "catboost_ambos": "CatBoost", "mediana_global": "Mediana global"}.get(pre_m, pre_m)
    out.append(html.Div([
        kpi("Mejor antes del estreno", nombre_pre, (f"Bloque 2 · Artista + canción · " if pre_m.startswith("catboost") else "Única previsión disponible · ")
            + f"error medio {num(pre_e)} escuchas", foco=True, texto=True),
        kpi("Mejor después del estreno", f"Actualización día {best_post[1]}" if best_post else "—",
            f"Bloque 5 · Escuchas reales · error medio {num(best_post[2])} escuchas" if best_post else "No hay actualizaciones antes de este hito", texto=True),
        kpi("Cuánto ayuda esperar una semana", pct(sem[2], pre_e) if sem else "—",
            "de error al actualizar con las escuchas de los 7 primeros días" if sem else ("Este hito se cierra antes de tener una semana de datos"
                                                                                          if D.DIAS_H[h] <= 7 else "Para este hito no hay actualización del día 7")),
    ], className="kpis"))
    T = L.tabla_bloques(h)
    if T:
        lo, hi = min(T.values()), max(T.values())
        best = min(T, key=T.get)
        filas = []
        for b in ["artista", "ambos", "cancion"]:
            celdas = [html.Th([html.Span(str(L.BLOQUE_NUM[b]), className="tag2"), {"ambos": "Artista + canción", "artista": "Artista", "cancion": "Canción"}[b]])]
            for a in L.ALGOS:
                v = T.get((b, a))
                celdas.append(html.Td([f"{v:.1f}".replace(".", ","), html.Em("★ el mejor") if (b, a) == best else None] if v is not None else "—",
                                      className="best" if (b, a) == best else None, style={"background": color_mae(v, lo, hi)} if v is not None else None))
            filas.append(html.Tr(celdas))
        hm = html.Table([html.Thead(html.Tr([html.Th("")] + [html.Th(n) for n in L.ALGOS.values()])), html.Tbody(filas)], className="hm")
        izq = [html.H2("Antes del estreno: ¿qué información sirve más?"),
               html.P(f"Error medio a {etq} por bloque de información (filas) y algoritmo (columnas). Más verde = menos error.", className="sub"), hm,
               html.Div(["💡 ", html.B({"ambos": "Artista + canción", "artista": "Solo artista", "cancion": "Solo canción"}[best[0]]),
                         f" es el mejor bloque y {L.ALGOS[best[1]]} el mejor algoritmo a {etq}."
                         + (f" Ajustar por la exposición previa del artista baja el error de {num(T[best])} a {num(L.mae_pre(h, 'catboost_exposicion'))}." if L.mae_pre(h, "catboost_exposicion") else "")],
                        className="insight")]
    else:
        izq = [html.H2("Antes del estreno"), html.P("Para el 2.º año no hay modelos por bloques: la única previsión antes del estreno es la mediana global de las canciones de entrenamiento.", className="sub")]
    refs = []
    for m, nombre, tag in [("catboost_exposicion", "CatBoost ajustado por exposición", blq(2, "+ ajuste")), ("mediana_global", "Lo típico: mediana de todas", blq(4, "Referencias")),
                           ("mediana_artista", "Lo típico del artista", blq(4, "Referencias"))]:
        v = L.mae_pre(h, m)
        if v is None:
            continue
        vd = L.veredicto(h, m)
        txt = ""
        if vd and vd["v"] in ("mejora", "empeora", "inconcluyente") and vd["ref"] == "catboost_ambos":
            ic = f"IC 95 %: {vd['lo']:+.0f} a {vd['hi']:+.0f}".replace("-", "−")
            txt = {"mejora": f"Mejora significativa frente a CatBoost ({ic})", "empeora": f"Peor que CatBoost de forma significativa ({ic})",
                   "inconcluyente": f"Empata con CatBoost: la diferencia no es significativa ({ic})"}[vd["v"]]
        refs.append(html.Div([html.Div([html.B(nombre), " ", tag, html.Small(txt)]), html.Strong(f"{v:.1f}".replace(".", ","))], className="ref"))
    der = [html.H2("Referencias"), html.P("Modelos sencillos para saber si los complejos aportan algo.", className="sub")] + refs
    vd = L.veredicto(h, "mediana_global")
    if vd and vd["v"] == "inconcluyente":
        der.append(html.Div(f"⚠️ A {etq}, predecir «lo típico» de todas las canciones ({num(L.mae_pre(h, 'mediana_global'))}) no es peor que CatBoost sin ajuste "
                            f"({num(L.mae_pre(h, 'catboost_ambos'))}): la diferencia no es significativa."
                            + (" Por eso el modelo recomendado es el ajustado por exposición." if pre_m == "catboost_exposicion" else ""), className="insight rojo"))
    out.append(html.Div([html.Div(izq, className="card"), html.Div(der, className="card")], className="two"))
    # mejora por corte
    if post:
        fig = go.Figure(go.Bar(x=[c[0] for c in cortes], y=[c[2] for c in cortes], marker_color=[L.COLOR["pre"]] + [L.COLOR["post"]] * len(post),
                               text=[f"{c[2]:.1f}".replace(".", ",") for c in cortes], textposition="outside",
                               customdata=["" ] + [pct(c[2], pre_e) for c in post], hovertemplate="%{x}: %{y:,.1f} escuchas · %{customdata}<extra></extra>"))
        for c in post:
            fig.add_annotation(x=c[0], y=0, text=f"<b>{pct(c[2], pre_e)}</b>", showarrow=False, yshift=-34, font=dict(color="#166441"))
        estilo_fig(fig, 290, x=None, y="Error medio (escuchas)")
        fig.update_layout(margin=dict(l=58, r=10, t=20, b=60))
        texto = ["💡 " + " ".join(f"Con el día {c[1]}, {pct(c[2], pre_e)}." for c in post), html.Br(), html.Br(),
                 "El método de cada día se eligió en validación, no en test, para no hacer trampa."]
        out.append(html.Div([html.H2("¿Cuánto mejora al ir llegando escuchas reales?"),
                             html.P(f"Error medio a {etq} según el día en que se actualiza la previsión."
                                    + (" Todas las actualizaciones mejoran de forma significativa a la previsión de referencia de los experimentos (IC 95 %)."
                                       if all(L.post_seleccionado(h, c[1])["veredicto"] == "mejora" for c in post) else ""), className="sub"),
                             html.Div([dcc.Graph(figure=fig, config=CFG_EST), html.Div(texto, className="insight", style={"margin": 0})],
                                      style={"display": "grid", "gridTemplateColumns": "minmax(0,1fr) 380px", "gap": "20px", "alignItems": "center"})],
                            className="card", style={"marginTop": "14px"}))
    # tabla global
    cols = [0] + L.CORTES
    filas = []
    for hh in L.HITOS:
        base = L.mae_mejor_pre(hh)
        cel = []
        for k in cols:
            v = base if k == 0 else (float(L.post_seleccionado(hh, k)["mae"]) if L.post_seleccionado(hh, k) is not None else None)
            if v is None:
                cel.append(html.Td("—", className="na"))
            else:
                cel.append(html.Td([html.B(f"{v:.1f}".replace(".", ",")), html.Small(pct(v, base)) if k else None]))
        filas.append(html.Tr([html.Th(L.ETIQ[hh])] + cel, className="selr" if hh == h else None))
    out.append(html.Div([html.H2("Todos los hitos de un vistazo"),
                         html.P("Error medio del mejor modelo para cada hito (filas) según el día en que se hace la previsión (columnas). Debajo, la mejora frente a antes del estreno.", className="sub"),
                         html.Table([html.Thead(html.Tr([html.Th("Hito que se predice", className="l"), html.Th("Antes del estreno")] + [html.Th(f"Día {k}") for k in L.CORTES])),
                                     html.Tbody(filas)], className="ov")], className="card", style={"marginTop": "14px"}))
    out.append(html.Details([html.Summary([html.B("Detalles técnicos"), " · todos los modelos y métricas, intervalos de confianza, método elegido en cada corte"]),
                             html.Div(tabla_metricas(), style={"overflow": "auto", "maxHeight": "420px"})], className="card"))
    return out


def tabla_metricas():
    m = L.MET.copy()
    m = m[m["etapa"].isin(["pre-release", "post-release"])]
    rows = [html.Tr([html.Td(r["etapa"], className="l"), html.Td(L.ETIQ.get(str(r["horizonte"]), r["horizonte"])), html.Td(int(r["corte"]) if pd.notna(r["corte"]) else 0),
                     html.Td(D.METODOS.get(r["modelo"], r["modelo"]), className="l"), html.Td(f"{r['mae']:.2f}".replace(".", ",")),
                     html.Td("✓" if r["seleccionado_en_validacion"] == True else ""), html.Td(r["veredicto"] or "")])  # noqa: E712
            for _, r in m.sort_values(["etapa", "horizonte", "corte", "mae"]).iterrows()]
    return html.Table([html.Thead(html.Tr([html.Th("Etapa", className="l"), html.Th("Hito"), html.Th("Día"), html.Th("Modelo", className="l"), html.Th("MAE"),
                                           html.Th("Elegido en validación"), html.Th("Veredicto")])), html.Tbody(rows)])


def mini_fig(cid, series_pts, X=365):
    s = D.acumulado_serie(cid)
    fig = go.Figure()
    ymax = [10]
    for pts, col, w, dash in series_pts:
        if pts:
            fig.add_trace(go.Scatter(x=[a for a, _ in pts], y=[b for _, b in pts], mode="lines+markers", line=dict(color=col, width=w, dash=dash), marker=dict(size=5, color=col),
                                     hovertemplate="Día %{x}: %{y:,.0f}<extra></extra>"))
            ymax += [b for _, b in pts]
    estilo_fig(fig, 230, x=None)
    fig.update_layout(margin=dict(l=48, r=8, t=8, b=30))
    ticks_dias(fig, X)
    fig.update_yaxes(range=[0, max(ymax) * 1.1], separatethousands=True)
    return fig


def bloque_cancion(n, titulo, desc, filas, cid, d, h_mae):
    """filas: [(nombre, color, valores{h}, mae, mejor, puntos)]."""
    hs = ["1", "7", "30", "180", "365"]
    reales = {h: (L.real_hito(cid, h) if d >= D.DIAS_H[h] else None) for h in hs}
    s = D.acumulado_serie(cid)
    real_pts = [(i, float(s[i])) for i in range(0, min(d, 365) + 1)] if s is not None and d > 0 else []
    fig = mini_fig(cid, [(pts, col, 2.6 if mejor else 1.6, "dash" if mejor else "dot") for _, col, _, _, mejor, pts in filas] + [(real_pts, L.COLOR["real"], 3, None)])
    if d <= 365:
        fig.add_vline(x=d, line=dict(color=L.COLOR["post"], width=1, dash="dot"))
    body = []
    for nombre, col, vals, mae, mejor, _ in filas:
        cel = []
        for h in hs:
            v = vals.get(h)
            err = None
            if v is not None and reales[h]:
                e = round((v - reales[h]) / reales[h] * 100)
                err = html.Span(f"{'+' if e > 0 else '−' if e < 0 else ''}{abs(e)} %", className="err " + ("g" if abs(e) < 20 else "b"))
            cel.append(html.Td([num(v), err] if v is not None else "—"))
        body.append(html.Tr([html.Th([html.Span(className="sw", style={"background": col}), nombre, html.Em("★ mejor") if mejor else None])] + cel +
                            [html.Td(num(mae) if mae is not None else "—", className="mae")]))
    tab = html.Table([html.Thead(html.Tr([html.Th("Modelo", className="l")] + [html.Th(L.ETIQ_CORTA[h]) for h in hs] + [html.Th(f"Error medio a {L.ETIQ[h_mae]}*")])),
                      html.Tbody(body)], className="mt")
    return html.Div([html.Div([html.Span(str(n), className="tag"), html.Div([html.H3(titulo), html.P(desc, className="sub")])], className="bh"),
                     html.Div([dcc.Graph(figure=fig, config=CFG), tab], className="bg")], className="card blk")


def modelos_cancion(cid, d, h_mae):
    p = D.preds(cid)
    r = D.CAT.loc[cid]
    out = [html.Div([html.Div([portada(r["cancion"], "cover", 44), html.Div([html.H1(r["cancion"], style={"fontSize": "24px"}),
                                                                           html.P(f"{r['artista']} · mirando el día {d}")])], style={"display": "flex", "gap": "14px", "alignItems": "center"}),
                     html.Span(estado_txt(cid, (dict(fecha=FECHA0))["fecha"]), className="pill")], className="hero", style={"padding": "12px 20px", "marginTop": "14px"})]
    hs = ["1", "7", "30", "180", "365"]
    cerr = [h for h in hs if d >= D.DIAS_H[h]]
    out.append(html.Div([html.Span("Real hasta el día elegido ·")] + [html.Span([f"{L.ETIQ[h]} ", html.B(num(L.real_hito(cid, h)))]) for h in cerr]
                        + ([html.Span("Los demás hitos aún no se han cerrado", style={"color": "#52665e"})] if len(cerr) < 5 else []), className="realbar"))
    if not len(p):
        out.append(html.Div([html.B("Esta canción no tiene previsiones"), "Solo las canciones del periodo de test (estrenadas desde el 14 jun 2017) tienen previsión de los modelos."], className="card vacio"))
        return out
    algos = [("catboost", "CatBoost"), ("xgboost", "XGBoost"), ("mlp", "Red neuronal (MLP)")]
    for b, titulo, desc in [("artista", "Solo con datos del artista", "Solo variables del artista, con su historial antes del estreno."),
                            ("ambos", "Artista + canción", "Datos del artista y de la propia canción. Es el bloque que mejor funciona en todos los horizontes."),
                            ("cancion", "Solo con datos de la canción", "Solo variables de la propia canción, sin saber quién la canta.")]:
        maes = {a: L.mae_pre(h_mae, f"{a}_{b}") for a, _ in algos}
        validos = {a: v for a, v in maes.items() if v is not None}
        best = min(validos, key=validos.get) if validos else None
        filas = [(n, L.COLOR[a], {h: L._val(p, f"{a}_{b}", h) for h in hs}, maes[a], a == best, L.puntos_pre(p, f"{a}_{b}")) for a, n in algos]
        out.append(bloque_cancion(L.BLOQUE_NUM[b], titulo, desc, filas, cid, d, h_mae))
    refs = []
    for m in ["catboost_exposicion", "mediana_artista_nov", "mediana_global"]:
        vals = {h: L._val(p, m, h) for h in hs}
        if any(v is not None for v in vals.values()):
            refs.append((L.NOMBRE[m], L.COLOR[m] if m != "catboost_exposicion" else "#2f6fbf", vals, L.mae_pre(h_mae, m if m != "mediana_artista_nov" else "mediana_artista"), False, L.puntos_pre(p, m)))
    if refs:
        bi = min(range(len(refs)), key=lambda i: refs[i][3] if refs[i][3] is not None else 1e9)
        refs[bi] = refs[bi][:4] + (True,) + refs[bi][5:]
        out.append(bloque_cancion(4, "Referencias y ajustes", "Puntos de comparación sencillos y el ajuste por exposición previa del artista.", refs, cid, d, h_mae))
    ks = sorted({k for h in L.HITOS for k in L.actualizaciones(p, h)})
    post = []
    for i, k in enumerate(ks):
        vals = {h: L.actualizaciones(p, h).get(k) for h in hs}
        if all(v is None for v in vals.values()):
            continue
        r_ = L.post_seleccionado(h_mae, k)
        post.append((f"Actualización del día {k}", L.COLOR_POST_ANTERIOR[min(i, 3)] if i < len(ks) - 1 else L.COLOR["post"], vals,
                     float(r_["mae"]) if r_ is not None else None, False, L.puntos_actual(cid, d, 365, k_fijo=k)))
    if post:
        bi = min(range(len(post)), key=lambda i: post[i][3] if post[i][3] is not None else 1e9)
        post[bi] = post[bi][:4] + (True,) + post[bi][5:]
        out.append(bloque_cancion(5, "Después del estreno", "La previsión se corrige con las escuchas reales que van llegando.", post, cid, d, h_mae))
    out.append(html.P(f"* Error medio a {L.ETIQ[h_mae]}: MAE en escuchas sobre las canciones de test, el mismo para todas las canciones. Los % bajo cada cifra son el error en esta canción "
                      "(verde si es menor del 20 %). La línea más gruesa de cada gráfico es la mejor del bloque.", className="sub", style={"marginTop": "10px"}))
    return out


@app.callback(Output("m-intro", "children"), Output("m-chips", "children"), Output("m-gen", "className"), Output("m-can", "className"),
              Output("m-general", "children"), Output("m-cancion", "children"),
              Input("hito-m", "data"), Input("modo-m", "data"), Input("dia-c", "data"), Input("vista", "data"))
def render_modelos(h, modo, dc, vista):
    if vista != "modelos":
        raise PreventUpdate
    n = L.canciones_test(h)
    intro = ("Medimos el error medio (MAE): de media, por cuántas escuchas se equivoca cada modelo en las canciones de test"
             + (f" ({num(n)} para este hito)" if n else "") + ". Cuanto más bajo, mejor.")
    ch = chips("chm", [(L.ETIQ[x], x) for x in L.HITOS], h)
    if modo == "cancion":
        if not dc:
            cont = html.Div([html.B("Elige una canción"), "Usa el buscador de arriba y vuelve aquí con «Ver esta canción por bloques»."], className="card vacio", style={"marginTop": "14px"})
        else:
            cont = modelos_cancion(dc["id"], dc["dia"], h if h != "L" else "365")
        return intro, ch, None, "sel", None, cont
    return intro, ch, "sel", None, modelos_general(h), None


if __name__ == "__main__":
    app.run(debug=False)
