"""Funciones comunes a XGBoost y MLP pre-release: datos, particiones, controles y evaluación.

Reproduce exactamente el protocolo de ``pre_release_catboost_model.py`` (noviembre):
- corte temporal = fecha en el percentil 80 de las fechas con ``escuchas_1d`` observada;
- regla de madurez: una canción entra en entrenamiento si ``fecha_lanzamiento + horizonte <= corte``;
- test = canciones con etiqueta y ``fecha_lanzamiento >= corte``;
- validación: el primer 40 % de las fechas elegibles da el historial inicial y el 60 % restante
  se divide en tres bloques consecutivos; en cada bloque solo se entrena con canciones cuya
  etiqueta ya se conocía al empezar el bloque (``fecha + horizonte <= inicio``).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEMILLA = 42

# Columnas que nunca pueden ser entradas del modelo: etiquetas (presentes o futuras),
# información capturada después del estreno e identificadores que actuarían como atajo.
PROHIBIDAS = {
    "id", "artist", "song", "musicbrainz_mbid", "fecha_lanzamiento",
    "escuchas_1d", "escuchas_7d", "escuchas_30d", "escuchas_180d", "escuchas_365d",
    "escuchas_largo_plazo", "dias_observados_largo_plazo",
}
CATEGORICAS = ("genres", "key", "mode", "mes_lanzamiento", "dia_semana_lanzamiento")
CAMPOS_APP = [
    "id", "artist", "song", "fecha_lanzamiento", "horizonte_dias", "modelo",
    "con_historial_escuchas", "escuchas_observadas", "escuchas_previstas",
]
NOMBRES_MODELO = {
    "mediana_global": "Mediana global",
    "mediana_artista": "Mediana por artista",
    "catboost_artista": "CatBoost · artista",
    "catboost_cancion": "CatBoost · canción",
    "catboost_ambos": "CatBoost · artista + canción",
    "xgboost_artista": "XGBoost · artista",
    "xgboost_cancion": "XGBoost · canción",
    "xgboost_ambos": "XGBoost · artista + canción",
    "mlp_artista": "MLP · artista",
    "mlp_cancion": "MLP · canción",
    "mlp_ambos": "MLP · artista + canción",
}


# ---------------------------------------------------------------- rutas y datos
def configurar_raiz(raiz: str | Path | None = None) -> Path:
    """Devuelve la raíz del proyecto. En Colab monta Drive; fuera de Colab usa TFG_BA_RAIZ."""
    if raiz is None:
        raiz = os.environ.get("TFG_BA_RAIZ")
    if raiz is None:
        try:
            from google.colab import drive  # type: ignore

            drive.mount("/content/drive")
            raiz = "/content/drive/MyDrive/TFG BA"
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Indica la raíz del proyecto o define TFG_BA_RAIZ.") from exc
    raiz = Path(raiz)
    for carpeta in ("data_processing", "modelling/pre_release/comun"):
        ruta = str(raiz / carpeta)
        if ruta not in sys.path:
            sys.path.insert(0, ruta)
    return raiz


def cargar_datos(raiz: Path) -> pd.DataFrame:
    """Lee la misma tabla que CatBoost (features_pre_release.csv) con las mismas comprobaciones."""
    datos = pd.read_csv(raiz / "processed_data/features_pre_release.csv", dtype={"id": "string"})
    datos["fecha_lanzamiento"] = pd.to_datetime(datos["fecha_lanzamiento"], errors="raise")
    if datos["id"].duplicated().any() or datos["fecha_lanzamiento"].isna().any():
        raise ValueError("Se necesita un ID único y una fecha válida por canción.")
    return datos


def conjuntos_variables(variables_cancion, variables_artista, variables_calendario) -> dict[str, list[str]]:
    """Mismos tres conjuntos que CatBoost; el calendario entra en los tres."""
    return {
        "artista": [*variables_artista, *variables_calendario],
        "cancion": [*variables_cancion, *variables_calendario],
        "ambos": [*variables_artista, *variables_cancion, *variables_calendario],
    }


def calcular_corte(datos: pd.DataFrame) -> pd.Timestamp:
    fechas = sorted(datos.loc[datos["escuchas_1d"].notna(), "fecha_lanzamiento"].unique())
    return pd.Timestamp(fechas[int(0.8 * len(fechas))])


# ---------------------------------------------------------------- particiones
def _sin_solape_mbid(datos, a, b, texto):
    comunes = set(datos.loc[a, "musicbrainz_mbid"].dropna()) & set(datos.loc[b, "musicbrainz_mbid"].dropna())
    if comunes:
        raise ValueError(f"{len(comunes)} grabaciones de MusicBrainz aparecen en {texto}.")


def particiones_cv(datos: pd.DataFrame, dias: int, corte: pd.Timestamp) -> list[dict]:
    """Tres bloques de validación temporal idénticos a los de CatBoost."""
    fechas = datos["fecha_lanzamiento"]
    y = datos[f"escuchas_{dias}d"]
    disponibles = fechas + pd.Timedelta(days=dias)
    elegibles = y.notna() & disponibles.le(corte)
    fechas_elegibles = np.sort(fechas.loc[elegibles].unique())
    bloques = np.array_split(fechas_elegibles[int(0.4 * len(fechas_elegibles)):], 3)
    folds = []
    for fold, bloque in enumerate(bloques, start=1):
        inicio, fin = pd.Timestamp(bloque[0]), pd.Timestamp(bloque[-1])
        entreno = elegibles & disponibles.le(inicio)
        validacion = elegibles & fechas.between(inicio, fin)
        # Controles de fuga: etiquetas de entrenamiento conocidas al empezar la validación,
        # validación posterior al entrenamiento y sin grabaciones compartidas.
        assert disponibles.loc[entreno].max() <= inicio
        assert fechas.loc[entreno].max() < inicio
        assert not (entreno & validacion).any()
        _sin_solape_mbid(datos, entreno, validacion, f"entrenamiento y validación (fold {fold})")
        folds.append({
            "horizonte_dias": dias, "fold": fold, "inicio_validacion": inicio.date(),
            "fin_validacion": fin.date(), "ultima_etiqueta_entreno": disponibles.loc[entreno].max().date(),
            "canciones_entreno": int(entreno.sum()), "canciones_validacion": int(validacion.sum()),
            "_entreno": entreno.to_numpy(), "_validacion": validacion.to_numpy(),
        })
    return folds


def particion_test(datos: pd.DataFrame, dias: int, corte: pd.Timestamp):
    fechas = datos["fecha_lanzamiento"]
    y = datos[f"escuchas_{dias}d"]
    entreno = y.notna() & fechas.add(pd.Timedelta(days=dias)).le(corte)
    prueba = y.notna() & fechas.ge(corte)
    assert fechas.add(pd.Timedelta(days=dias)).loc[entreno].max() <= corte
    _sin_solape_mbid(datos, entreno, prueba, "ambos lados del corte")
    return entreno.to_numpy(), prueba.to_numpy()


def tabla_folds(folds: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{k: v for k, v in f.items() if not k.startswith("_")} for f in folds])


# ---------------------------------------------------------------- controles de fuga
def comprobar_variables(conjuntos: dict[str, list[str]]) -> None:
    for nombre, campos in conjuntos.items():
        prohibidas = PROHIBIDAS.intersection(campos)
        if prohibidas:
            raise ValueError(f"El conjunto {nombre} contiene variables prohibidas: {prohibidas}")
        if any("popularity" in c or "playcount" in c or "listeners" in c for c in campos):
            raise ValueError(f"El conjunto {nombre} contiene popularidad capturada a posteriori.")


def comprobar_historial_artista(datos: pd.DataFrame, horizontes) -> pd.DataFrame:
    """Recalcula el historial del artista solo con etiquetas ya disponibles en la fecha de cada canción.

    Para cada canción y horizonte d se cuentan las canciones anteriores del mismo artista cuya
    ventana de d días ya había terminado (fecha_previa + d <= fecha_actual) y se toma la mediana
    de sus escuchas. Si coincide con las columnas del CSV, el historial no usa información futura.
    """
    filas = []
    tabla = datos[["artist", "fecha_lanzamiento", *[f"escuchas_{d}d" for d in horizontes]]].copy()
    tabla = tabla.loc[tabla["artist"].fillna("").str.strip().ne("")]
    for dias in horizontes:
        col = f"escuchas_{dias}d"
        mediana = pd.Series(np.nan, index=datos.index)
        cuenta = pd.Series(0, index=datos.index)
        for _, g in tabla.groupby("artist", sort=False):
            g = g.sort_values("fecha_lanzamiento", kind="stable")
            validas = g.loc[g[col].notna()]
            fin_ventana = validas["fecha_lanzamiento"] + pd.Timedelta(days=dias)
            for idx, fecha in g["fecha_lanzamiento"].items():
                conocidas = validas.loc[fin_ventana.le(fecha), col]
                cuenta.loc[idx] = len(conocidas)
                if len(conocidas):
                    mediana.loc[idx] = conocidas.median()
        dif_mediana = ~np.isclose(mediana, datos[f"mediana_artista_{dias}d"], equal_nan=True)
        dif_cuenta = cuenta.ne(datos[f"lanzamientos_con_datos_{dias}d"])
        filas.append({
            "horizonte_dias": dias,
            "canciones_con_historial": int(cuenta.gt(0).sum()),
            "discrepancias_mediana": int(dif_mediana.sum()),
            "discrepancias_recuento": int(dif_cuenta.sum()),
        })
    return pd.DataFrame(filas)


def verificar_referencia_30d(datos, raiz, corte) -> pd.DataFrame:
    """Contrasta corte, tamaños, IDs, observados y MAE de las medianas con noviembre."""
    entreno, prueba = particion_test(datos, 30, corte)
    y = datos["escuchas_30d"]
    mediana = y[entreno].median()
    mae_global = float(np.abs(y[prueba] - mediana).mean())
    mae_artista = float(np.abs(y[prueba] - datos.loc[prueba, "mediana_artista_30d"].fillna(mediana)).mean())
    base = pd.read_csv(raiz / "modelled_data/predicciones_baseline_pre_release.csv", dtype={"id": "string"})
    base = base.dropna(subset=["escuchas_30d"])
    cruce = datos.loc[prueba, ["id", "escuchas_30d"]].merge(
        base[["id", "escuchas_30d"]], on="id", how="outer", suffixes=("", "_noviembre"), indicator=True
    )
    metricas = pd.read_csv(raiz / "modelled_data/metricas_catboost_pre_release.csv")
    ref = metricas.query("horizonte_dias == 30 and grupo == 'total'").set_index("modelo")["mae"]
    filas = [
        ("Fecha de corte", "2017-06-14", str(corte.date())),
        ("Canciones de entrenamiento a 30 d", 9565, int(entreno.sum())),
        ("Canciones de test a 30 d", 5566, int(prueba.sum())),
        ("IDs de test que coinciden con noviembre", 5566, int(cruce["_merge"].eq("both").sum())),
        ("IDs solo en una de las dos tablas", 0, int(cruce["_merge"].ne("both").sum())),
        ("Escuchas observadas distintas", 0, int((cruce["escuchas_30d"] != cruce["escuchas_30d_noviembre"]).sum())),
        ("MAE mediana global", round(ref["mediana_global"], 2), round(mae_global, 2)),
        ("MAE mediana por artista", round(ref["mediana_artista"], 2), round(mae_artista, 2)),
    ]
    tabla = pd.DataFrame(filas, columns=["comprobacion", "referencia_noviembre", "esta_corrida"])
    tabla["coincide"] = tabla["referencia_noviembre"].astype(str).eq(tabla["esta_corrida"].astype(str))
    return tabla


# ---------------------------------------------------------------- evaluación
def mae(y, pred) -> float:
    return float(np.mean(np.abs(np.asarray(y, dtype=float) - np.asarray(pred, dtype=float))))


def predicciones_medianas(datos, dias, entreno, prueba) -> dict[str, np.ndarray]:
    y = datos[f"escuchas_{dias}d"]
    mediana = y[entreno].median()
    return {
        "mediana_global": np.full(int(prueba.sum()), mediana),
        "mediana_artista": datos.loc[prueba, f"mediana_artista_{dias}d"].fillna(mediana).to_numpy(),
    }


def metricas_y_predicciones(datos, dias, prueba, modelos: dict[str, np.ndarray]):
    """Mismo formato que metricas_/predicciones_catboost_pre_release.csv."""
    y = datos.loc[prueba, f"escuchas_{dias}d"]
    con_historial = datos.loc[prueba, f"lanzamientos_con_datos_{dias}d"].gt(0)
    grupos = {
        "total": np.ones(len(y), dtype=bool),
        "con_historial_escuchas": con_historial.to_numpy(),
        "sin_historial_escuchas": (~con_historial).to_numpy(),
    }
    metricas, predicciones = [], []
    for nombre, pred in modelos.items():
        error = np.abs(y.to_numpy() - pred)
        for grupo, mascara in grupos.items():
            metricas.append({
                "horizonte_dias": dias, "modelo": nombre, "grupo": grupo,
                "canciones_evaluadas": int(mascara.sum()),
                "mae": float(error[mascara].mean()) if mascara.any() else np.nan,
            })
        predicciones.append(datos.loc[prueba, ["id", "artist", "song", "fecha_lanzamiento"]].assign(
            horizonte_dias=dias, modelo=nombre, con_historial_escuchas=con_historial,
            escuchas_observadas=y, escuchas_previstas=pred,
        ))
    return pd.DataFrame(metricas), pd.concat(predicciones, ignore_index=True)


def resumir_cv(detalle: pd.DataFrame, parametros: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Media y desviación del MAE de los tres bloques; gana la menor media (desempate: más simple)."""
    claves = ["horizonte_dias", "modelo"]
    resumen = detalle.groupby([*claves, *parametros], as_index=False).agg(
        mae_cv=("mae_validacion", "mean"), desviacion_cv=("mae_validacion", "std"),
    )
    ganadores = resumen.sort_values([*claves, "mae_cv", *parametros]).drop_duplicates(claves)
    return resumen, ganadores.reset_index(drop=True)


def imprimir_resumen_cv(resumen, ganadores, parametros, dias, modelo):
    r = resumen.query("horizonte_dias == @dias and modelo == @modelo").sort_values("mae_cv")
    g = ganadores.query("horizonte_dias == @dias and modelo == @modelo").iloc[0]
    print(f"  Resumen {modelo} · {dias} d · MAE medio de validación ± desviación (3 bloques):")
    for _, fila in r.iterrows():
        marca = "  ← ganadora" if all(fila[p] == g[p] for p in parametros) else ""
        conf = " · ".join(f"{p}={fila[p]:g}" if isinstance(fila[p], (int, float, np.number)) else f"{p}={fila[p]}"
                          for p in parametros)
        print(f"    {conf} → {fila['mae_cv']:.2f} ± {fila['desviacion_cv']:.2f}{marca}")
    print("  Criterio: menor MAE medio de los tres bloques temporales de validación.", flush=True)


# ---------------------------------------------------------------- comparación
def tabla_comparativa(metricas: pd.DataFrame) -> pd.DataFrame:
    """Tabla por horizonte con MAE, mejora frente a la mediana global y desglose con/sin historial."""
    ancho = metricas.pivot_table(index=["horizonte_dias", "modelo"], columns="grupo",
                                 values=["mae", "canciones_evaluadas"])
    ancho.columns = [f"{a}_{b}" for a, b in ancho.columns]
    ancho = ancho.reset_index()
    ref = ancho.loc[ancho["modelo"].eq("mediana_global")].set_index("horizonte_dias")["mae_total"]
    tabla = pd.DataFrame({
        "horizonte_dias": ancho["horizonte_dias"],
        "modelo": ancho["modelo"],
        "canciones": ancho["canciones_evaluadas_total"].astype(int),
        "mae": ancho["mae_total"],
        "mejora_vs_mediana_global_pct": 100 * (1 - ancho["mae_total"] / ancho["horizonte_dias"].map(ref)),
        "canciones_con_historial": ancho["canciones_evaluadas_con_historial_escuchas"].astype(int),
        "mae_con_historial": ancho["mae_con_historial_escuchas"],
        "canciones_sin_historial": ancho["canciones_evaluadas_sin_historial_escuchas"].astype(int),
        "mae_sin_historial": ancho["mae_sin_historial_escuchas"],
    })
    return tabla.sort_values(["horizonte_dias", "mae"]).reset_index(drop=True)


def mae_por_bloque_test(predicciones: pd.DataFrame, bloques: int = 3) -> pd.DataFrame:
    """Divide el test en tramos temporales consecutivos con el mismo número de fechas."""
    filas = []
    for dias, p in predicciones.groupby("horizonte_dias"):
        fechas = np.sort(pd.to_datetime(p["fecha_lanzamiento"]).unique())
        for b, tramo in enumerate(np.array_split(fechas, bloques), start=1):
            ini, fin = pd.Timestamp(tramo[0]), pd.Timestamp(tramo[-1])
            sub = p.loc[pd.to_datetime(p["fecha_lanzamiento"]).between(ini, fin)]
            for modelo, s in sub.groupby("modelo"):
                filas.append({"horizonte_dias": dias, "bloque_test": b, "desde": ini.date(), "hasta": fin.date(),
                              "modelo": modelo, "canciones": len(s),
                              "mae": mae(s["escuchas_observadas"], s["escuchas_previstas"])})
    return pd.DataFrame(filas)


def bootstrap_diferencia(y, pred_a, pred_b, repeticiones=2000, semilla=SEMILLA):
    """IC 95 % bootstrap pareado de MAE(a) - MAE(b) sobre las mismas canciones (Efron y Tibshirani, 1993)."""
    rng = np.random.default_rng(semilla)
    ea, eb = np.abs(y - pred_a), np.abs(y - pred_b)
    n = len(y)
    difs = np.array([np.mean(ea[i] - eb[i]) for i in (rng.integers(0, n, n) for _ in range(repeticiones))])
    return float(np.mean(ea - eb)), float(np.percentile(difs, 2.5)), float(np.percentile(difs, 97.5))


# ---------------------------------------------------------------- gráficos
COLORES = {"mediana": "#9ca3af", "catboost": "#245c78", "xgboost": "#c2410c", "mlp": "#7c3aed"}


def _color(modelo):
    return next((c for k, c in COLORES.items() if modelo.startswith(k)), "#6b7280")


def graficar_mae(tabla: pd.DataFrame, dias: int, titulo: str | None = None):
    t = tabla.query("horizonte_dias == @dias").sort_values("mae", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(t) + 1.2))
    barras = ax.barh([NOMBRES_MODELO.get(m, m) for m in t["modelo"]], t["mae"],
                     color=[_color(m) for m in t["modelo"]])
    for barra, valor in zip(barras, t["mae"]):
        ax.text(barra.get_width(), barra.get_y() + barra.get_height() / 2, f" {valor:.2f}", va="center", fontsize=9)
    ax.set(xlabel="MAE de test (escuchas del panel)", title=titulo or f"MAE de test · {dias} días")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def graficar_prediccion_observado(predicciones: pd.DataFrame, dias: int, modelos: list[str]):
    """Dispersión en escala symlog y MAE por tramo de escuchas observadas."""
    p = predicciones.query("horizonte_dias == @dias and modelo in @modelos")
    fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(13, 4.8))
    limite = max(p["escuchas_observadas"].max(), p["escuchas_previstas"].max(), 1)
    for modelo in modelos:
        s = p.loc[p["modelo"].eq(modelo)]
        ax1.scatter(s["escuchas_observadas"], s["escuchas_previstas"], s=8, alpha=0.25,
                    color=_color(modelo), label=NOMBRES_MODELO.get(modelo, modelo))
    ax1.plot([0, limite], [0, limite], "--", color="#374151", linewidth=1)
    ax1.set(xscale="symlog", yscale="symlog", xlabel="Escuchas observadas", ylabel="Escuchas previstas",
            title=f"Predicción frente a observado · {dias} d")
    ax1.legend(fontsize=8, markerscale=2)
    cortes = [-0.5, 0.5, 10, 50, 200, 1000, np.inf]
    etiquetas = ["0", "1–10", "11–50", "51–200", "201–1000", ">1000"]
    p = p.assign(tramo=pd.cut(p["escuchas_observadas"], cortes, labels=etiquetas),
                 err=(p["escuchas_previstas"] - p["escuchas_observadas"]).abs())
    por_tramo = p.groupby(["tramo", "modelo"], observed=False)["err"].mean().unstack()
    anchura = 0.8 / max(len(modelos), 1)
    x = np.arange(len(etiquetas))
    for i, modelo in enumerate(modelos):
        ax2.bar(x + i * anchura, por_tramo[modelo].reindex(etiquetas), anchura, color=_color(modelo),
                alpha=0.35 + 0.65 * (i + 1) / len(modelos), label=NOMBRES_MODELO.get(modelo, modelo))
    cuenta = p.loc[p["modelo"].eq(modelos[0])].groupby("tramo", observed=False).size().reindex(etiquetas)
    ax2.set_xticks(x + anchura * (len(modelos) - 1) / 2, [f"{e}\n(n={n})" for e, n in zip(etiquetas, cuenta)])
    ax2.set(yscale="log", xlabel="Tramo de escuchas observadas", ylabel="MAE (escala log)",
            title="Error absoluto medio por tramo")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    return fig


def guardar_tablas(tablas: dict[str, pd.DataFrame], carpeta: Path) -> None:
    carpeta.mkdir(parents=True, exist_ok=True)
    for nombre, tabla in tablas.items():
        tabla.to_csv(carpeta / f"{nombre}.csv", index=False)
        print(f"  guardado modelled_data/{nombre}.csv · {len(tabla)} filas")


# ---------------------------------------------------------------- validación: tablas y gráficos
def folds_ganadores(detalle: pd.DataFrame, ganadores: pd.DataFrame, parametros: list[str]) -> pd.DataFrame:
    """MAE de cada bloque de validación para la configuración elegida."""
    claves = ["horizonte_dias", "modelo", *parametros]
    return detalle.merge(ganadores[claves], on=claves)[["horizonte_dias", "modelo", "fold", "mae_validacion"]]


def folds_catboost(raiz: Path) -> pd.DataFrame:
    """Mismo dato para CatBoost a partir de los CSV de noviembre (mismos bloques)."""
    detalle = pd.read_csv(raiz / "modelled_data/detalle_cv_catboost_pre_release.csv")
    ganadores = pd.read_csv(raiz / "modelled_data/mejores_parametros_catboost_pre_release.csv")
    return folds_ganadores(detalle, ganadores, ["depth", "learning_rate", "iterations"])


def tabla_folds_comparada(*tablas: pd.DataFrame) -> pd.DataFrame:
    t = pd.concat(tablas, ignore_index=True)
    return t.pivot_table(index=["horizonte_dias", "fold"], columns="modelo", values="mae_validacion").round(2)


def graficar_cv(resumen: pd.DataFrame, ganadores: pd.DataFrame, parametros: list[str], dias: int, modelo: str):
    r = resumen.query("horizonte_dias == @dias and modelo == @modelo").sort_values("mae_cv").reset_index(drop=True)
    g = ganadores.query("horizonte_dias == @dias and modelo == @modelo").iloc[0]
    etiquetas = [" / ".join(f"{p}={fila[p]}" for p in parametros) for _, fila in r.iterrows()]
    gana = r[parametros].eq(g[parametros]).all(axis=1)
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(r) + 1.3))
    ax.barh(etiquetas, r["mae_cv"], xerr=r["desviacion_cv"], capsize=3,
            color=np.where(gana, _color(modelo), "#d1d5db"))
    ax.invert_yaxis()
    ax.set(xlabel="MAE medio de validación ± desviación entre bloques (escuchas)",
           title=f"{NOMBRES_MODELO.get(modelo, modelo)} · {dias} d · configuraciones evaluadas")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig
