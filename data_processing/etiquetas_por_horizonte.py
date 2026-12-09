"""Enlaza las fechas de MusicBrainz y calcula las etiquetas de escucha."""

import re
import shutil
import tarfile
import tempfile
import unicodedata
from collections import defaultdict
from datetime import date
from pathlib import Path
import pandas as pd
from collections.abc import Collection, Sequence
from escuchas_music4all import leer_acumulado_largo_plazo, leer_ventanas_diarias


_ESCAPES = {"t": "\t", "n": "\n", "r": "\r", "\\": "\\"}
_TABLAS = {"artist_credit", "recording", "track", "medium", "release_country", "release_unknown_country"}


def _normalizar(texto):
    texto = re.sub(r"\\([tnr\\])", lambda m: _ESCAPES[m[1]], texto)
    return " ".join(unicodedata.normalize("NFKC", texto).casefold().split())


def _extraer_tablas(archivo, destino, claves):
    artistas = {artista for artista, _ in claves}
    pendientes = _TABLAS.copy()
    creditos = {}
    candidatos = defaultdict(set)
    with tarfile.open(archivo, "r|bz2", bufsize=1024 * 1024) as tar:
        for miembro in tar:
            ruta = Path(miembro.name)
            tabla = ruta.name
            if not miembro.isfile() or ruta.parent != Path("mbdump") or tabla not in pendientes:
                continue
            print(f"MusicBrainz · leyendo {tabla}", flush=True)
            with tar.extractfile(miembro) as entrada:
                if tabla == "artist_credit":
                    for linea in entrada:
                        identificador, texto, *_ = linea.decode("utf-8").split("\t", 2)
                        artista = _normalizar(texto)
                        if artista in artistas:
                            creditos[identificador] = artista
                elif tabla == "recording" and "artist_credit" not in pendientes:
                    _buscar_grabaciones(entrada, creditos, claves, candidatos)
                elif tabla == "track":
                    buscadas = None
                    if pendientes.isdisjoint({"artist_credit", "recording"}):
                        buscadas = _grabaciones_unicas(candidatos)
                    with (destino / tabla).open("wb") as salida:
                        for linea in entrada:
                            _, _, grabacion, medio, *_ = linea.split(b"\t", 4)
                            if buscadas is None or int(grabacion) in buscadas:
                                salida.write(grabacion + b"\t" + medio.rstrip(b"\n") + b"\n")
                else:
                    with (destino / tabla).open("wb") as salida:
                        shutil.copyfileobj(entrada, salida)
            pendientes.remove(tabla)
            if not pendientes:
                break
    if pendientes:
        raise ValueError(f"Faltan tablas en el dump: {', '.join(sorted(pendientes))}")
    if (destino / "recording").exists():
        with (destino / "recording").open("rb") as entrada:
            _buscar_grabaciones(entrada, creditos, claves, candidatos)
    return candidatos


def _buscar_grabaciones(entrada, creditos, claves, candidatos):
    for linea in entrada:
        identificador, mbid, titulo, credito, *_, video = linea.rstrip(b"\n").split(b"\t")
        artista = creditos.get(credito.decode("ascii"))
        if artista is None or video != b"f":
            continue
        clave = (artista, _normalizar(titulo.decode("utf-8")))
        if clave in claves:
            candidatos[clave].add((int(identificador), mbid.decode("ascii")))


def _grabaciones_unicas(candidatos):
    return {next(iter(items))[0] for items in candidatos.values() if len(items) == 1}


def _fecha_edicion(anio, mes, dia):
    """Ordena por la primera fecha posible y conserva la precisión original."""
    try:
        completa = mes != b"\\N" and dia != b"\\N"
        inicio = date(int(anio), 1 if mes == b"\\N" else int(mes), 1 if dia == b"\\N" else int(dia))
    except ValueError:
        return None
    return inicio, not completa


def _primeras_fechas(destino, buscadas):
    medios = defaultdict(set)
    with (destino / "track").open("rb") as entrada:
        for linea in entrada:
            grabacion, medio = map(int, linea.split(b"\t"))
            if grabacion in buscadas:
                medios[medio].add(grabacion)

    ediciones = defaultdict(set)
    with (destino / "medium").open("rb") as entrada:
        for linea in entrada:
            medio, edicion, *_ = linea.split(b"\t", 2)
            grabaciones = medios.pop(int(medio), None)
            if grabaciones:
                ediciones[int(edicion)].update(grabaciones)

    primeras = {}
    for tabla in ("release_country", "release_unknown_country"):
        with (destino / tabla).open("rb") as entrada:
            for linea in entrada:
                edicion, *_, anio, mes, dia = linea.rstrip(b"\n").split(b"\t")
                grabaciones = ediciones.get(int(edicion))
                if not grabaciones:
                    continue
                fecha = _fecha_edicion(anio, mes, dia)
                if fecha is None:
                    continue
                for grabacion in grabaciones:
                    if grabacion not in primeras or fecha < primeras[grabacion]:
                        primeras[grabacion] = fecha
    return {grabacion: fecha.isoformat() for grabacion, (fecha, parcial) in primeras.items() if not parcial}


def cruzar_fechas_musicbrainz(catalogo: pd.DataFrame, archivo: Path) -> pd.DataFrame:
    """Relaciona título y artista con la primera fecha documentada de cada grabación."""
    canciones = [
        (identificador, (_normalizar(artista), _normalizar(titulo)))
        for identificador, artista, titulo in catalogo[["id", "artist", "song"]].itertuples(index=False, name=None)
    ]
    with tempfile.TemporaryDirectory() as temporal:
        destino = Path(temporal)
        candidatos = _extraer_tablas(archivo, destino, {clave for _, clave in canciones})
        fechas = _primeras_fechas(destino, _grabaciones_unicas(candidatos))

    filas = []
    for identificador, clave in canciones:
        items = candidatos.get(clave, ())
        if len(items) != 1:
            filas.append((identificador, None, None, "ambiguo" if items else "sin_coincidencia"))
            continue
        grabacion, mbid = next(iter(items))
        lanzamiento = fechas.get(grabacion)
        filas.append((identificador, mbid, lanzamiento, "fecha_completa" if lanzamiento else "fecha_incompleta"))
    return pd.DataFrame(filas, columns=["id", "musicbrainz_mbid", "fecha_lanzamiento", "estado_musicbrainz"])


HORIZONTES_PRE_RELEASE = (1, 7, 30, 180, 365)


def calcular_escuchas_post_lanzamiento(
    lanzamientos: pd.DataFrame,
    diarias: pd.DataFrame,
    *,
    inicio_cobertura: str | pd.Timestamp,
    fin_cobertura: str | pd.Timestamp,
    ids_cubiertos: Collection[str],
    horizontes: Sequence[int] = (7, 30),
) -> pd.DataFrame:
    """Suma escuchas desde el día 0 en ventanas completas del panel.

    lanzamientos contiene id y fecha_lanzamiento. diarias contiene id, fecha y
    escuchas, con una fila por canción y día. Los límites son inclusivos y deben
    corresponder al periodo de observación de la fuente. ids_cubiertos identifica
    las canciones para las que se ha verificado cobertura en esa fuente.
    """
    inicio = pd.Timestamp(inicio_cobertura).normalize()
    fin = pd.Timestamp(fin_cobertura).normalize()
    if pd.isna(inicio) or pd.isna(fin) or inicio > fin:
        raise ValueError("El periodo de cobertura debe tener dos fechas válidas y ordenadas.")

    resultado = lanzamientos[["id", "fecha_lanzamiento"]].copy()
    if resultado["id"].isna().any():
        raise ValueError("La tabla de lanzamientos contiene IDs vacíos.")
    resultado["fecha_lanzamiento"] = pd.to_datetime(
        resultado["fecha_lanzamiento"], format="%Y-%m-%d", errors="raise"
    ).dt.normalize()

    eventos = diarias[["id", "fecha", "escuchas"]].copy()
    eventos["fecha"] = pd.to_datetime(eventos["fecha"], errors="raise").dt.normalize()
    if eventos[["id", "fecha", "escuchas"]].isna().any().any():
        raise ValueError("La tabla diaria contiene IDs, fechas o recuentos vacíos.")
    if eventos.duplicated(["id", "fecha"]).any():
        raise ValueError("La tabla diaria debe tener una fila por canción y día.")
    if (eventos["escuchas"] < 0).any() or (eventos["escuchas"] % 1 != 0).any():
        raise ValueError("Los recuentos diarios deben ser enteros no negativos.")

    eventos = eventos.merge(resultado, on="id", how="inner", validate="many_to_one")
    dia_relativo = (eventos["fecha"] - eventos["fecha_lanzamiento"]).dt.days
    lanzamiento = resultado["fecha_lanzamiento"]
    inicio_observado = lanzamiento.ge(inicio) & resultado["id"].isin(ids_cubiertos)

    for dias in horizontes:
        ventana_completa = inicio_observado & (lanzamiento + pd.Timedelta(days=dias - 1)).le(fin)
        recuentos = eventos.loc[dia_relativo.between(0, dias - 1)].groupby("id")["escuchas"].sum()
        resultado[f"cobertura_{dias}d"] = ventana_completa
        resultado[f"escuchas_{dias}d"] = (
            resultado["id"].map(recuentos).fillna(0).astype("Int64").where(ventana_completa)
        )

    return resultado


def calcular_horizontes_desde_sqlite(
    lanzamientos: pd.DataFrame, archivo: Path, tam_lote: int = 500
) -> pd.DataFrame:
    """Calcula las ventanas fijas y el acumulado observado a partir del día 366."""
    if lanzamientos["id"].isna().any() or lanzamientos["id"].duplicated().any():
        raise ValueError("La tabla de lanzamientos necesita un ID único por canción.")
    resultados = []
    for inicio_lote in range(0, max(1, len(lanzamientos)), tam_lote):
        lote = lanzamientos.iloc[inicio_lote : inicio_lote + tam_lote]
        diarias, inicio, fin, ids = leer_ventanas_diarias(
            archivo, lote, max_dias=max(HORIZONTES_PRE_RELEASE)
        )
        resultados.append(calcular_escuchas_post_lanzamiento(
            lote, diarias, inicio_cobertura=inicio, fin_cobertura=fin,
            ids_cubiertos=ids, horizontes=HORIZONTES_PRE_RELEASE,
        ))
    resultado = pd.concat(resultados, ignore_index=True)
    lanzamientos_iso = resultado[["id", "fecha_lanzamiento"]].assign(
        fecha_lanzamiento=lambda datos: datos["fecha_lanzamiento"].dt.strftime("%Y-%m-%d")
    )
    largo_plazo = leer_acumulado_largo_plazo(archivo, lanzamientos_iso)
    resultado = resultado.merge(largo_plazo, on="id", how="left", validate="one_to_one")
    resultado["dias_observados_largo_plazo"] = resultado["dias_observados_largo_plazo"].fillna(0)
    resultado["cobertura_largo_plazo"] = resultado["dias_observados_largo_plazo"].gt(0)
    return resultado
