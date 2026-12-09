"""Agrega las escuchas diarias y gestiona su almacenamiento en SQLite."""

import shutil
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
import pandas as pd
from collections import Counter


INICIO_LFM_2B = "2005-02-14"
FIN_LFM_2B = "2020-03-20"


def guardar_escuchas_diarias(origen: Path, destino: Path, tam_bloque: int = 500_000):
    """Agrega el archivo completo en SQLite usando almacenamiento en disco."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporal:
        local = Path(temporal) / destino.name
        with closing(sqlite3.connect(local)) as db:
            db.execute("""
                CREATE TABLE diarias (
                    id TEXT, fecha TEXT, escuchas INTEGER NOT NULL,
                    PRIMARY KEY (id, fecha)
                ) WITHOUT ROWID
            """)
            filas = descartadas = 0
            with pd.read_csv(
                origen, sep="\t", compression="bz2", chunksize=tam_bloque,
                usecols=["track_id", "timestamp"], dtype="string",
            ) as bloques:
                for bloque in bloques:
                    if bloque.isna().any().any():
                        raise ValueError("Hay escuchas sin ID o marca temporal.")
                    fechas = pd.to_datetime(
                        bloque["timestamp"], format="%Y-%m-%d %H:%M:%S", errors="raise"
                    ).dt.strftime("%Y-%m-%d")
                    valido = fechas.between(INICIO_LFM_2B, FIN_LFM_2B)
                    descartadas += int((~valido).sum())
                    diarios = bloque.loc[valido].assign(fecha=fechas.loc[valido]).groupby(["track_id", "fecha"]).size()
                    with db:
                        db.executemany(
                            """INSERT INTO diarias VALUES (?, ?, ?)
                               ON CONFLICT(id, fecha) DO UPDATE
                               SET escuchas = escuchas + excluded.escuchas""",
                            ((i, f, int(n)) for (i, f), n in diarios.items()),
                        )
                    filas += len(bloque)
                    if filas % (tam_bloque * 20) == 0:
                        print(f"{filas:,} eventos procesados", flush=True)
            total, pares = db.execute("SELECT SUM(escuchas), COUNT(*) FROM diarias").fetchone()
            if total is None or total != filas - descartadas:
                raise ValueError("El total agregado no coincide con los eventos dentro del periodo.")
            resumen = {
                "eventos_leidos": filas,
                "eventos_fuera_de_periodo": descartadas,
                "eventos_agregados": total,
                "pares_cancion_dia": pares,
            }
            with db:
                db.execute(
                    "CREATE TABLE cobertura AS SELECT MIN(fecha) inicio, MAX(fecha) fin FROM diarias"
                )
                db.execute("CREATE TABLE resumen_proceso (indicador TEXT PRIMARY KEY, valor INTEGER NOT NULL)")
                db.executemany("INSERT INTO resumen_proceso VALUES (?, ?)", resumen.items())
        with tempfile.TemporaryDirectory(dir=destino.parent) as entrega:
            copia = Path(entrega) / destino.name
            shutil.copyfile(local, copia)
            copia.replace(destino)
    return resumen


def leer_ventanas_diarias(archivo: Path, lanzamientos: pd.DataFrame, *, max_dias: int = 30):
    """Carga solo los días de interés y devuelve la cobertura del archivo completo."""
    if not archivo.is_file():
        raise FileNotFoundError(archivo)
    with closing(sqlite3.connect(archivo)) as db:
        inicio, fin = db.execute("SELECT inicio, fin FROM cobertura").fetchone()
        _cargar_objetivos(db, lanzamientos)
        ids = {
            row[0] for row in db.execute("""
                SELECT o.id FROM objetivos o
                WHERE EXISTS (SELECT 1 FROM diarias d WHERE d.id = o.id)
            """)
        }
        diarias = pd.read_sql_query("""
            SELECT d.id, d.fecha, d.escuchas
            FROM objetivos o CROSS JOIN diarias d
            WHERE d.id = o.id AND d.fecha BETWEEN o.fecha AND date(o.fecha, ?)
        """, db, params=(f"+{max_dias - 1} days",)).astype({"escuchas": "int64"})
    return diarias, inicio, fin, ids


def leer_acumulado_largo_plazo(archivo: Path, lanzamientos: pd.DataFrame) -> pd.DataFrame:
    """Suma en SQLite los días observables a partir del día 366."""
    if not archivo.is_file():
        raise FileNotFoundError(archivo)
    with closing(sqlite3.connect(archivo)) as db:
        _cargar_objetivos(db, lanzamientos)
        return pd.read_sql_query("""
            WITH ventanas AS (
                SELECT o.id, MAX(c.inicio, date(o.fecha, '+365 days')) AS desde, c.fin
                FROM objetivos o CROSS JOIN cobertura c
                WHERE EXISTS (SELECT 1 FROM diarias d WHERE d.id = o.id)
            )
            SELECT v.id, COALESCE(SUM(d.escuchas), 0) AS escuchas_largo_plazo,
                   CAST(julianday(v.fin) - julianday(v.desde) AS INTEGER) + 1
                       AS dias_observados_largo_plazo
            FROM ventanas v LEFT JOIN diarias d
                ON d.id = v.id AND d.fecha BETWEEN v.desde AND v.fin
            WHERE v.desde <= v.fin
            GROUP BY v.id, v.desde, v.fin
        """, db).astype({"escuchas_largo_plazo": "Int64", "dias_observados_largo_plazo": "Int64"})


def _cargar_objetivos(db: sqlite3.Connection, lanzamientos: pd.DataFrame) -> None:
    objetivos = lanzamientos[["id", "fecha_lanzamiento"]].dropna()
    db.execute("CREATE TEMP TABLE objetivos (id TEXT PRIMARY KEY, fecha TEXT)")
    db.executemany("INSERT INTO objetivos VALUES (?, ?)", objetivos.itertuples(index=False, name=None))


def agregar_escuchas_diarias(
    archivo: Path,
    ids: set[str] | None = None,
    *,
    max_filas: int | None = None,
    tam_bloque: int = 500_000,
) -> pd.DataFrame:
    """Cuenta eventos de escucha por canción y día en el TSV de Music4All-Onion."""
    totales = Counter()
    with pd.read_csv(
        archivo,
        sep="\t",
        usecols=["track_id", "timestamp"],
        dtype="string",
        compression="bz2",
        chunksize=tam_bloque,
        nrows=max_filas,
    ) as bloques:
        for bloque in bloques:
            if ids is not None:
                bloque = bloque.loc[bloque["track_id"].isin(ids)]
            if bloque[["track_id", "timestamp"]].isna().any().any():
                raise ValueError("Hay escuchas sin ID de canción o marca temporal.")

            fechas = pd.to_datetime(
                bloque["timestamp"], format="%Y-%m-%d %H:%M:%S", errors="raise"
            ).dt.normalize()
            diarios = bloque.assign(fecha=fechas).groupby(["track_id", "fecha"]).size()
            totales.update(diarios.to_dict())

    resultado = pd.DataFrame.from_records(
        ((track_id, fecha, cantidad) for (track_id, fecha), cantidad in totales.items()),
        columns=["id", "fecha", "escuchas"],
    )
    return resultado.astype({"id": "string", "fecha": "datetime64[ns]", "escuchas": "int64"}).sort_values(
        ["id", "fecha"], ignore_index=True
    )
