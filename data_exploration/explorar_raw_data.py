import tarfile
from pathlib import Path

import pandas as pd


def leer_catalogo_music4all(carpeta: Path):
    """Carga las tres tablas tal como llegan de Music4All."""
    archivos = ("id_information.csv", "id_genres.csv", "id_metadata.csv")
    return {
        nombre: pd.read_csv(carpeta / nombre, sep="\t", dtype="string", keep_default_na=False)
        for nombre in archivos
    }


def explorar_music4all(carpeta: Path):
    """Resume los tres archivos de catálogo y comprueba si sus IDs coinciden."""
    return resumir_catalogo_music4all(leer_catalogo_music4all(carpeta))


def audio_numerico(metadata: pd.DataFrame):
    campos = ["danceability", "energy", "valence", "tempo", "duration_ms"]
    return metadata[campos].apply(pd.to_numeric, errors="coerce")


def resumir_catalogo_music4all(tablas):
    ids_originales = tablas["id_information.csv"]["id"]
    ids_catalogo = pd.Index(ids_originales[ids_originales.str.strip().ne("")].unique())
    resumen, ausentes = [], []
    for nombre, tabla in tablas.items():
        ids_validos = tabla.loc[tabla["id"].str.strip().ne(""), "id"]
        ids = pd.Index(ids_validos.unique())
        resumen.append({
            "archivo": nombre,
            "filas": len(tabla),
            "columnas": len(tabla.columns),
            "ids_unicos": len(ids),
            "filas_con_id_repetido": int(ids_validos.duplicated(keep=False).sum()),
            "ids_fuera_del_catalogo": len(ids.difference(ids_catalogo)),
            "ids_del_catalogo_ausentes": len(ids_catalogo.difference(ids)),
        })
        for campo in tabla:
            valores = tabla[campo]
            sin_valor = valores.isna() | valores.str.strip().eq("").fillna(False)
            ausentes.append((nombre, campo, int(sin_valor.sum())))

    generos = tablas["id_genres.csv"][["id", "genres"]].dropna().assign(
        genero=lambda datos: datos["genres"].str.split(",")
    ).explode("genero")
    generos["genero"] = generos["genero"].str.strip()
    frecuentes = (
        generos.loc[generos["genero"].ne("")]
        .drop_duplicates(["id", "genero"])["genero"]
        .value_counts().head(10).rename_axis("genero").rename("canciones")
    )
    audio = audio_numerico(tablas["id_metadata.csv"])
    return (
        pd.DataFrame(resumen),
        pd.DataFrame(ausentes, columns=["archivo", "campo", "ausentes"]),
        frecuentes,
        audio.describe().T,
        ids_catalogo,
    )


def explorar_muestra_escuchas(archivo: Path, ids_catalogo: pd.Index, *, tam_bloque: int = 500_000):
    """Describe el archivo completo y devuelve las primeras filas como ejemplo."""
    canciones, usuarios = set(), set()
    filas_leidas = invalidas = 0
    primera_fecha = ultima_fecha = pd.NaT
    columnas_ejemplos = ["track_id", "timestamp"]
    ejemplos = pd.DataFrame(columns=columnas_ejemplos, dtype="string")
    proximo_aviso = 10_000_000
    with pd.read_csv(archivo, sep="\t", compression="bz2", dtype="string", chunksize=tam_bloque) as bloques:
        for eventos in bloques:
            if len(ejemplos) < 5:
                ejemplos = pd.concat(
                    [ejemplos, eventos[columnas_ejemplos].head(5 - len(ejemplos))], ignore_index=True
                )
            canciones.update(eventos["track_id"].dropna().unique())
            usuarios.update(eventos["user_id"].dropna().unique())
            fechas = pd.to_datetime(eventos["timestamp"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
            invalidas += int(fechas.isna().sum())
            minimo, maximo = fechas.min(), fechas.max()
            if pd.notna(minimo) and (pd.isna(primera_fecha) or minimo < primera_fecha):
                primera_fecha = minimo
            if pd.notna(maximo) and (pd.isna(ultima_fecha) or maximo > ultima_fecha):
                ultima_fecha = maximo
            filas_leidas += len(eventos)
            if filas_leidas >= proximo_aviso:
                print(f"{filas_leidas:,} eventos leídos", flush=True)
                proximo_aviso = (filas_leidas // 10_000_000 + 1) * 10_000_000

    resumen = pd.Series({
        "filas_leidas": filas_leidas,
        "canciones_distintas": len(canciones),
        "canciones_fuera_del_catalogo": len(canciones.difference(ids_catalogo)),
        "usuarios_distintos": len(usuarios),
        "marcas_temporales_invalidas_o_ausentes": invalidas,
        "primera_fecha": primera_fecha,
        "ultima_fecha": ultima_fecha,
    }, name="valor")
    return resumen, ejemplos


def explorar_cabecera_musicbrainz(archivo: Path) -> pd.Series:
    """Comprueba que el archivo abre y lee la cabecera anterior a las tablas."""
    detalle = {"archivo": archivo.name, "bytes": archivo.stat().st_size}
    with tarfile.open(archivo, "r|bz2") as dump:
        for miembro in dump:
            nombre = miembro.name.removeprefix("./")
            if not miembro.isfile():
                continue
            if nombre.startswith("mbdump/"):
                detalle["primera_tabla_en_el_archivo"] = nombre.split("/", 1)[1]
                break
            if nombre in {"TIMESTAMP", "SCHEMA_SEQUENCE"}:
                with dump.extractfile(miembro) as entrada:
                    detalle[nombre.lower()] = entrada.read(1024).decode("utf-8").strip()
        else:
            raise ValueError("No se encontró una tabla de MusicBrainz tras la cabecera.")
    return pd.Series(detalle, name="valor")
