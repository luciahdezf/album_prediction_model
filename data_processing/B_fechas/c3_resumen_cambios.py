"""C3 · Resume cobertura, ceros y distribución antes/después para las canciones corregidas y recuperadas."""
import sys
import pandas as pd
c = pd.read_csv(sys.argv[1]); filas = []
for dec in ["corregida", "recuperada", "corregida+recuperada"]:
    x = c[c.decision.isin(dec.split("+"))]
    for mom in ["antes", "despues"]:
        y = x[x.momento == mom]
        f = {"conjunto": dec, "momento": mom, "canciones": y.id.nunique()}
        for h in ["1d", "7d", "30d", "365d", "segundo_anio"]:
            col = f"escuchas_{h}"; v = y[col].dropna()
            f[f"con_etiqueta_{h}"] = len(v); f[f"ceros_{h}"] = int((v == 0).sum()); f[f"mediana_{h}"] = v.median() if len(v) else None
        f["mediana_cuota_previas"] = y.cuota_previas_hasta_dia364.median()
        f["suma_escuchas_previas"] = y.escuchas_previas.sum()
        filas.append(f)
r = pd.DataFrame(filas); r.to_csv(sys.argv[2], index=False); print(r.T.to_string())
