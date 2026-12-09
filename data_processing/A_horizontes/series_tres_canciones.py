"""Bloque A · Serie diaria completa de las canciones elegidas para el contraste manual."""
import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--sqlite", type=Path, required=True)
p.add_argument("--salida", type=Path, required=True)
p.add_argument("ids", nargs="+")
a = p.parse_args()
with closing(sqlite3.connect(f"file:{a.sqlite.as_posix()}?mode=ro&immutable=1", uri=True)) as db:
    marcas = ",".join("?" * len(a.ids))
    serie = pd.read_sql_query(f"SELECT id, fecha, escuchas FROM diarias WHERE id IN ({marcas}) ORDER BY id, fecha",
                              db, params=a.ids)
serie.to_csv(a.salida, index=False)
print(serie.groupby("id")["escuchas"].agg(["count", "sum"]))
