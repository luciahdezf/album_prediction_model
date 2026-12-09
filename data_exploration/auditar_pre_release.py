import pandas as pd


HORIZONTES = ("1d", "7d", "30d", "180d", "365d", "largo_plazo")


def auditar_pre_release(datos: pd.DataFrame):
    """Revisa cobertura, coherencia de etiquetas y discrepancias de fechas."""
    for campo in ("id", "estado_musicbrainz"):
        if datos[campo].isna().any():
            raise ValueError(f"Hay filas sin {campo}.")
    if datos["id"].duplicated().any():
        raise ValueError("El dataset debe tener una fila por canción.")

    filas = []
    for horizonte in HORIZONTES:
        cubierta = datos[f"cobertura_{horizonte}"].eq(True)
        escuchas = datos[f"escuchas_{horizonte}"]
        filas.append({
            "horizonte": horizonte,
            "con_cobertura": int(cubierta.sum()),
            "sin_cobertura": int((~cubierta).sum()),
            "ceros_observados": int((cubierta & escuchas.eq(0)).sum()),
            "incoherencias_cobertura": int(cubierta.ne(escuchas.notna()).sum()),
            "valores_negativos": int(escuchas.lt(0).sum()),
        })

    horizontes_fijos = HORIZONTES[:-1]
    monotonia = pd.Series({
        f"{corto} → {largo}": int(
            datos[f"escuchas_{largo}"].lt(datos[f"escuchas_{corto}"]).sum()
        )
        for corto, largo in zip(horizontes_fijos, horizontes_fijos[1:])
    }, name="acumulados decrecientes")

    fechas = datos.dropna(subset=["fecha_lanzamiento", "release"])[
        ["id", "artist", "song", "album_name", "release", "fecha_lanzamiento", "musicbrainz_mbid"]
    ].copy()
    fechas["anio_musicbrainz"] = pd.to_datetime(fechas["fecha_lanzamiento"], errors="raise").dt.year
    fechas["diferencia_anios"] = fechas["anio_musicbrainz"] - fechas["release"]
    diferencia = fechas["diferencia_anios"].abs()
    resumen_fechas = pd.Series({
        "años comparados": len(fechas),
        "mismo año": int(diferencia.eq(0).sum()),
        "un año de diferencia": int(diferencia.eq(1).sum()),
        "dos o más años de diferencia": int(diferencia.ge(2).sum()),
    }, name="canciones")
    discrepancias = fechas.loc[diferencia.ge(2)]
    muestra = discrepancias.sample(n=min(10, len(discrepancias)), random_state=42)
    return (
        datos["estado_musicbrainz"].value_counts().rename("canciones"),
        pd.DataFrame(filas),
        monotonia,
        resumen_fechas,
        muestra,
    )


def comparar_muestras_pre_release(datos: pd.DataFrame):
    """Compara la composición del catálogo, el enlace y la muestra con etiqueta a 30 días."""
    muestras = pd.DataFrame({
        "Catálogo": True,
        "Enlace único": datos["estado_musicbrainz"].isin(["fecha_completa", "fecha_incompleta"]),
        "Fecha completa": datos["estado_musicbrainz"].eq("fecha_completa"),
        "Etiqueta a 30 días": datos["cobertura_30d"].eq(True),
    }, index=datos.index)
    flujo = muestras.sum().rename("canciones").to_frame()
    flujo["% catálogo"] = 100 * flujo["canciones"] / len(datos)
    flujo["menos que en el paso anterior"] = -flujo["canciones"].diff().astype("Int64")

    # Una sola fuente de año para comparar también las canciones sin fecha de MusicBrainz.
    anio = pd.to_numeric(datos["release"], errors="coerce")
    decada = anio.floordiv(10).mul(10).astype("Int64").astype("string")
    periodo = decada.mask(anio.lt(1980), "Antes de 1980").fillna("Sin año")
    decadas = muestras.groupby(periodo).sum().reindex(
        ["Antes de 1980", *sorted(periodo.loc[anio.ge(1980)].unique()), "Sin año"], fill_value=0
    )
    decadas = decadas.loc[decadas["Catálogo"].gt(0)]

    generos = datos[["id", "genres"]].assign(
        genero=datos["genres"].astype("string").str.split(",")
    ).explode("genero")
    generos["genero"] = generos["genero"].str.strip()
    generos = generos.dropna(subset="genero").loc[lambda tabla: tabla["genero"].ne("")]
    generos = generos.drop_duplicates(["id", "genero"])
    comunes = generos["genero"].value_counts().head(8).index
    conteos_genero = generos.loc[generos["genero"].isin(comunes)].join(muestras, validate="many_to_one")
    conteos_genero = conteos_genero.groupby("genero")[muestras.columns].sum().reindex(comunes)
    return flujo, decadas, conteos_genero


def resumir_distribucion_etiquetas(datos: pd.DataFrame):
    """Calcula los percentiles entre canciones observables, incluidos los ceros."""
    filas = []
    etiquetas = {}
    for horizonte in HORIZONTES:
        cubierta = datos[f"cobertura_{horizonte}"].eq(True)
        valores = datos.loc[cubierta, f"escuchas_{horizonte}"].dropna()
        etiquetas[horizonte] = valores
        percentiles = valores.quantile([0.5, 0.9, 0.99])
        ceros = valores.eq(0).sum()
        filas.append({
            "horizonte": horizonte,
            "con etiqueta": len(valores),
            "sin etiqueta": len(datos) - len(valores),
            "ceros observados": ceros,
            "% ceros entre observadas": 100 * valores.eq(0).mean(),
            "mediana": percentiles.loc[0.5],
            "p90": percentiles.loc[0.9],
            "p99": percentiles.loc[0.99],
            "máximo": valores.max(),
        })
    return pd.DataFrame(filas).set_index("horizonte"), etiquetas
