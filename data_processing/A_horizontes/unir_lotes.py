"""Concatena los lotes por rango de ID y suma la actividad diaria del panel."""
import sys
from pathlib import Path
import pandas as pd

lotes, salida = Path(sys.argv[1]), Path(sys.argv[2])
salida.mkdir(parents=True, exist_ok=True)
for prefijo in ("A1_panel_por_id", "A3_recuento_independiente"):
    t = pd.concat([pd.read_csv(f, dtype={"id": "string"}) for f in sorted(lotes.glob(f"{prefijo}_*.csv"))])
    assert t["id"].is_unique
    t.to_csv(salida / f"{prefijo}.csv", index=False)
    print(prefijo, len(t))
a2 = pd.concat([pd.read_csv(f) for f in sorted(lotes.glob("A2_actividad_diaria_panel_*.csv"))])
a2 = a2.groupby("fecha", as_index=False).sum()
a2.to_csv(salida / "A2_actividad_diaria_panel.csv", index=False)
print("A2", len(a2), a2["escuchas_panel"].sum())
