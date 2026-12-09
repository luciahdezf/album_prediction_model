"""Pulso Musical · comprobaciones de extremo a extremo sin navegador (rediseño 9-12-2026).

Uso:  python verificar_app.py      (en la carpeta de la app, con datos_app/ preparado)
Termina con error si alguna comprobación falla.
"""
import pandas as pd

import app as A
import datos as D
import logica as L

ok = True


def check(nombre, cond, detalle=""):
    global ok
    ok &= bool(cond)
    print(("OK   " if cond else "FALLO") + f" · {nombre}" + (f" · {detalle}" if detalle else ""))


FIN = "vGpzymn8x5JdRIPU"
F = A.FECHA0
# 1. acumulados de Finesse frente a la serie diaria
s = pd.read_parquet(D.DIR / D.ORIGEN_SERIES)
s = s[s["id"] == FIN]
for d, esperado in [(6, 438), (7, 477)]:
    v, exacto, _ = D.acumulado(FIN, d)
    check(f"Finesse acumulado día {d}", v == esperado == s[s["dia"] <= d]["escuchas"].sum() and exacto, f"{v}")

# 2. mejor modelo por hito = menor MAE de test entre los modelos con predicciones
check("Mejor modelo antes del estreno por hito", L.MEJOR_PRE == {"1": "catboost_ambos", "7": "catboost_ambos", "30": "catboost_exposicion",
                                                                "180": "catboost_ambos", "365": "catboost_exposicion", "L": "mediana_global"}, str(L.MEJOR_PRE))
h6 = {f["h"]: f for f in L.hitos_cancion(FIN, 6)}
h7 = {f["h"]: f for f in L.hitos_cancion(FIN, 7)}
check("Finesse 1 semana: previsto el día 6 y real el día 7", h6["7"]["estado"] == "previsto" and h7["7"]["estado"] == "real" and h7["7"]["valor"] == 477)
check("Finesse 1 año: previsión del día 1 el día 6 y del día 7 el día 7", h6["365"]["k"] == 1 and h7["365"]["k"] == 7,
      f"{D.num(h6['365']['valor'])} -> {D.num(h7['365']['valor'])}")
check("Finesse antes del estreno a 1 año = CatBoost ajustado por exposición (1.773)", round(h7["365"]["esperado"]) == 1773 and h7["365"]["modelo_pre"] == "catboost_exposicion")
check("Finesse antes del estreno a 1 semana = CatBoost artista + canción (317)", round(h7["7"]["esperado"]) == 317 and h7["7"]["modelo_pre"] == "catboost_ambos")
check("Finesse segundo año: aún no empieza el día 7", h7["L"]["estado"] == "no_empieza")

# 3. buscador global
op = A.buscar("iridescence")
check("Buscador: «iridescence» encuentra el álbum", any(o["value"].startswith("a|") and "iridescence" in o["label"] for o in op))
op = A.buscar("finese drake".replace("finese", "finesse"))
check("Buscador: «finesse drake» encuentra la canción", any(o["value"] == "c|" + FIN for o in op))

# 4. álbum = suma de sus canciones
key = D.CAT.at["YSy0JXwIUY0XDKrK", "album_key"]
R = L.album_resumen(key, 30)
suma30 = sum(D.acumulado(c, 30)[0] for c in R["ids"])
check("iridescence día 30: real del álbum = suma de canciones (8.719)", R["real"][30] == suma30 == 8719, D.num(R["real"][30]))
check("iridescence: CASH (otra fecha) queda aparte", len(R["aparte"]) == 1 and R["aparte"]["cancion"].iloc[0] == "CASH")
check("iridescence antes del estreno a 1 año = suma del mejor modelo (11.809)", round({f["h"]: f for f in R["hitos"]}["365"]["esperado"]) == 11809)

# 5. artista
RA = L.artista_resumen("BROCKHAMPTON", "365", F)
check("BROCKHAMPTON 1 año: 50 canciones, 64.056 escuchas, 35 de 36 superan lo esperado",
      len(RA["df"]) == 50 and RA["df"]["real"].sum() == 64056 and (RA["comp"]["real"] > RA["comp"]["esperado"]).sum() == 35 and len(RA["comp"]) == 36)
check("BROCKHAMPTON: lanzamientos en orden de fecha del álbum", list(RA["lan"]["album"])[-1] == "iridescence")

# 6. métricas de la app = CSV de los experimentos
m = D.MET
for etapa, h, mod, esperado in [("pre-release", "30", "catboost_ambos", 114.331), ("pre-release", "365", "catboost_exposicion", 365.309),
                                ("pre-release", "180", "xgboost_ambos", 296.908), ("pre-release", "1", "mlp_ambos", 12.760)]:
    v = m[(m["etapa"] == etapa) & (m["horizonte"] == h) & (m["modelo"] == mod)]["mae"].iloc[0]
    check(f"MAE {mod} {h} d", abs(v - esperado) < 1e-3, f"{v:.3f}")
for h, k, esperado in [("365", 1, 360.107), ("365", 7, 248.688), ("365", 30, 183.483), ("365", 180, 62.491), ("L", 365, 104.119)]:
    r = L.post_seleccionado(h, k)
    check(f"MAE post-release {h} d corte {k}", abs(float(r["mae"]) - esperado) < 1e-3, f"{float(r['mae']):.3f}")
rec = m.dropna(subset=["mae_recalculado_app"])
rec = rec[rec["n_recalculado_app"] == rec["canciones_test"]]
check("MAE recalculado desde predicciones.parquet = MAE guardado", (rec["mae"] - rec["mae_recalculado_app"]).abs().max() < 1e-3,
      f"{len(rec)} filas, dif. máx. {(rec['mae'] - rec['mae_recalculado_app']).abs().max():.2e}")

# 7. sin fugas: nada posterior al día elegido en la línea real
fallos = 0
for d in [0, 1, 6, 7, 30, 180, 365, 400, 631]:
    out = A.render_cancion({"id": FIN, "dia": d, "max": 631, "fecha": F}, False, ["pre", "post_actual"], {"id": FIN})
    fig = out[6]
    fallos += sum(1 for t in fig.data if t.name == "Real" and max(t.x) > d)
check("Ninguna escucha posterior al día elegido entra en la línea real", fallos == 0)
check("La fecha del catálogo limita el día: Finesse el 5-7-2018 tiene 7 días", L.edad(FIN, "2018-07-05") == 7)
print("\nTODO CORRECTO" if ok else "\nHAY FALLOS")
raise SystemExit(0 if ok else 1)
