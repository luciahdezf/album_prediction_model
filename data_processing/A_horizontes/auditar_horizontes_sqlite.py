"""Bloque A · Recuento independiente de las etiquetas de horizonte desde SQLite.

Uso:  python auditar_horizontes_sqlite.py --raiz <carpeta con processed_data> --salida <carpeta modelled_data>

Entradas (solo lectura, la corrida de noviembre no se modifica):
  processed_data/escuchas_diarias.sqlite   tabla diarias(id, fecha, escuchas), cobertura(inicio, fin)
  processed_data/dataset_pre_release.csv   etiquetas guardadas en noviembre
Salidas en --salida:
  A1_panel_por_id.csv          primer y último evento, días activos y total por ID presente en el panel
  A2_actividad_diaria_panel.csv escuchas totales y canciones activas por día del panel
  A3_recuento_independiente.csv ventanas recalculadas por SQL para las canciones con fecha completa
"""
import argparse
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pandas as pd

DESPLAZAMIENTOS = {          # nombre: (desde, hasta) en días relativos al estreno (día 0), ambos inclusive
    "sql_previas_total": (-100000, -1),
    "sql_dia_menos1": (-1, -1),
    "sql_previas_365": (-365, -1),
    "sql_1d": (0, 0),
    "sql_7d": (0, 6),
    "sql_8d_incl_dia7": (0, 7),
    "sql_30d": (0, 29),
    "sql_180d": (0, 179),
    "sql_365d": (0, 364),
    "sql_366d_incl_dia365": (0, 365),
    "sql_dia364": (364, 364),
    "sql_dia365": (365, 365),
    "sql_segundo_anio": (365, 729),
    "sql_desde_dia365": (365, 100000),
}


def abrir(ruta: Path) -> sqlite3.Connection:
    # Solo lectura e inmutable: no crea bloqueos ni modifica el archivo original.
    return sqlite3.connect(f"file:{ruta.as_posix()}?mode=ro&immutable=1", uri=True)
# Nota: el script admite lotes por rango de ID (--desde/--hasta) para que cada ejecución sea corta;
# los ficheros parciales se concatenan después con unir_lotes.py.


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raiz", type=Path, required=True)
    p.add_argument("--salida", type=Path, required=True)
    p.add_argument("--sqlite", type=Path)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--desde", default="0", help="primer carácter de ID del lote (orden binario)")
    p.add_argument("--hasta", default="~", help="carácter de ID donde termina el lote (excluido)")
    a = p.parse_args()
    params = (a.desde, a.hasta)
    sufijo = f"_{a.desde}-{a.hasta}" if (a.desde, a.hasta) != ("0", "~") else ""
    sqlite_path = a.sqlite or a.raiz / "processed_data/escuchas_diarias.sqlite"
    dataset_path = a.dataset or a.raiz / "processed_data/dataset_pre_release.csv"
    a.salida.mkdir(parents=True, exist_ok=True)

    datos = pd.read_csv(dataset_path, dtype={"id": "string"},
                        usecols=["id", "estado_musicbrainz", "fecha_lanzamiento"])
    objetivos = datos.loc[datos["estado_musicbrainz"].eq("fecha_completa")
                          & datos["id"].ge(a.desde) & datos["id"].lt(a.hasta), ["id", "fecha_lanzamiento"]]

    with closing(abrir(sqlite_path)) as db:
        print(db.execute("SELECT * FROM cobertura").fetchall(), flush=True)
        print(db.execute("SELECT * FROM resumen_proceso").fetchall(), flush=True)

        t = time.time()
        por_id = pd.read_sql_query("""
            SELECT id, MIN(fecha) primer_evento, MAX(fecha) ultimo_evento,
                   COUNT(*) dias_con_escuchas, SUM(escuchas) escuchas_total
            FROM diarias WHERE id >= ? AND id < ? GROUP BY id""", db, params=params)
        por_id.to_csv(a.salida / f"A1_panel_por_id{sufijo}.csv", index=False)
        print(f"A1: {len(por_id):,} IDs en el panel ({time.time()-t:.0f}s)", flush=True)

        t = time.time()
        diaria = pd.read_sql_query("""
            SELECT fecha, SUM(escuchas) escuchas_panel, COUNT(*) canciones_activas
            FROM diarias WHERE id >= ? AND id < ? GROUP BY fecha ORDER BY fecha""", db, params=params)
        diaria.to_csv(a.salida / f"A2_actividad_diaria_panel{sufijo}.csv", index=False)
        print(f"A2: {len(diaria):,} días ({time.time()-t:.0f}s)", flush=True)

        t = time.time()
        db.execute("CREATE TEMP TABLE obj (id TEXT PRIMARY KEY, fecha TEXT)")
        db.executemany("INSERT INTO obj VALUES (?, ?)", objetivos.itertuples(index=False, name=None))
        sumas = ",\n".join(
            f"SUM(CASE WHEN r BETWEEN {d} AND {h} THEN e ELSE 0 END) AS {n}"
            for n, (d, h) in DESPLAZAMIENTOS.items()
        )
        recuento = pd.read_sql_query(f"""
            WITH ev AS (
              SELECT o.id, d.escuchas e,
                     CAST(julianday(d.fecha) - julianday(o.fecha) AS INTEGER) r
              FROM obj o JOIN diarias d ON d.id = o.id)
            SELECT id, MIN(r) primer_evento_rel, {sumas}
            FROM ev GROUP BY id""", db)
        recuento.to_csv(a.salida / f"A3_recuento_independiente{sufijo}.csv", index=False)
        print(f"A3: {len(recuento):,} canciones con fecha completa y eventos ({time.time()-t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
