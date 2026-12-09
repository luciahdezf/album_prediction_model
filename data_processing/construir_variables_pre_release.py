import numpy as np
import pandas as pd


HORIZONTES = (1, 7, 30, 180, 365)
VARIABLES_CANCION = (
    "genres", "duration_ms", "tempo", "energy", "danceability", "valence", "key", "mode",
)
VARIABLES_ARTISTA = (
    "lanzamientos_previos", "dias_desde_ultimo_lanzamiento",
    *(f"mediana_artista_{dias}d" for dias in HORIZONTES),
    *(f"lanzamientos_con_datos_{dias}d" for dias in HORIZONTES),
)
VARIABLES_CALENDARIO = ("mes_lanzamiento", "dia_semana_lanzamiento")


def construir_variables_pre_release(datos: pd.DataFrame) -> pd.DataFrame:
    """Prepara una fila por canción con variables disponibles antes de publicarla."""
    objetivos = [f"escuchas_{dias}d" for dias in HORIZONTES]
    columnas = [
        "id", "artist", "song", "musicbrainz_mbid", "fecha_lanzamiento",
        *VARIABLES_CANCION, *objetivos, "escuchas_largo_plazo", "dias_observados_largo_plazo",
    ]
    if datos["id"].isna().any() or datos["id"].duplicated().any():
        raise ValueError("Se necesita un ID único por canción.")

    completas = datos["estado_musicbrainz"].eq("fecha_completa")
    tabla = datos.loc[completas, columnas].copy().reset_index(drop=True)
    fechas = pd.to_datetime(tabla["fecha_lanzamiento"], format="%Y-%m-%d", errors="raise")
    if fechas.isna().any():
        raise ValueError("Hay canciones marcadas con fecha completa que carecen de fecha.")
    tabla["fecha_lanzamiento"] = fechas
    tabla["mes_lanzamiento"] = fechas.dt.month
    tabla["dia_semana_lanzamiento"] = fechas.dt.dayofweek

    historial = pd.DataFrame(index=tabla.index, columns=VARIABLES_ARTISTA, dtype=float)
    historial["lanzamientos_previos"] = 0
    for dias in HORIZONTES:
        historial[f"lanzamientos_con_datos_{dias}d"] = 0

    con_artista = tabla.loc[tabla["artist"].fillna("").str.strip().ne("")]
    for _, canciones in con_artista.sort_values("fecha_lanzamiento").groupby("artist", sort=False):
        dias_lanzamiento = canciones["fecha_lanzamiento"].to_numpy(dtype="datetime64[D]")
        anteriores = dias_lanzamiento.searchsorted(dias_lanzamiento, side="left")
        historial.loc[canciones.index, "lanzamientos_previos"] = anteriores
        tiene_anterior = anteriores > 0
        historial.loc[canciones.index[tiene_anterior], "dias_desde_ultimo_lanzamiento"] = (
            dias_lanzamiento[tiene_anterior] - dias_lanzamiento[anteriores[tiene_anterior] - 1]
        ).astype(int)

        for dias in HORIZONTES:
            valido = canciones[f"escuchas_{dias}d"].notna().to_numpy()
            disponibles = dias_lanzamiento[valido] + np.timedelta64(dias, "D")
            observadas = disponibles.searchsorted(dias_lanzamiento, side="right")
            historial.loc[canciones.index, f"lanzamientos_con_datos_{dias}d"] = observadas
            medianas = canciones.loc[valido, f"escuchas_{dias}d"].expanding().median().to_numpy()
            tiene_escuchas = observadas > 0
            historial.loc[canciones.index[tiene_escuchas], f"mediana_artista_{dias}d"] = (
                medianas[observadas[tiene_escuchas] - 1]
            )

    return pd.concat([tabla, historial], axis=1)
