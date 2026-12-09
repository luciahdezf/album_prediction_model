"""MLP pequeña en PyTorch con el mismo protocolo temporal que CatBoost.

- Arquitecturas comparadas: 64 → 32 y 128 → 64 unidades ocultas, ReLU, dropout 0,1.
- Optimizador AdamW (Loshchilov y Hutter, 2019), lr 1e-3, weight decay 1e-4, lotes de 256.
- Pérdida L1 (MAE). La etiqueta se divide por la media de escuchas del entrenamiento del fold para
  condicionar la optimización; la predicción se devuelve multiplicada, así que el MAE se mide en
  escuchas del panel.
- Parada temprana con paciencia 20 sobre el MAE del bloque de validación temporal (máx. 200 épocas).
  El modelo final se entrena con todo el histórico elegible durante la mediana de las mejores
  épocas de los tres bloques (no se usa el test para parar).
- Preprocesado ajustado solo con el entrenamiento de cada fold: imputación por mediana con
  indicador de ausencia, log1p en recuentos y duraciones con cola larga, estandarización, y
  one-hot con ``handle_unknown="infrequent_if_exist"`` (categorías nuevas o con menos de 10
  canciones van a una columna «infrecuente»).
"""

from __future__ import annotations

import copy
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from torch import nn

from pre_release_comun import (
    CATEGORICAS, SEMILLA, mae, metricas_y_predicciones, particion_test, particiones_cv,
    predicciones_medianas, resumir_cv, imprimir_resumen_cv,
)

ARQUITECTURAS = {"64-32": (64, 32), "128-64": (128, 64)}
DROPOUT = 0.1
TASA = 1e-3
WEIGHT_DECAY = 1e-4
LOTE = 256
EPOCAS_MAX = 200
PACIENCIA = 20
FRECUENCIA_MINIMA = 10
PARAMETROS = ["arquitectura"]


def fijar_semilla(semilla=SEMILLA):
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)


def _log1p_positivo(v):
    return np.log1p(np.clip(v, 0, None))


def _a_texto(x):
    return pd.DataFrame(x).astype("string").fillna("sin_dato").astype(str)


def construir_preprocesado(campos) -> ColumnTransformer:
    categoricas = [c for c in campos if c in CATEGORICAS]
    numericas = [c for c in campos if c not in CATEGORICAS]
    cola_larga = [c for c in numericas if c.startswith(("mediana_artista", "lanzamientos", "dias_desde"))
                  or c == "duration_ms"]
    simetricas = [c for c in numericas if c not in cola_larga]
    pasos = []
    if cola_larga:
        pasos.append(("num_log", Pipeline([
            ("imputar", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
            ("log1p", FunctionTransformer(_log1p_positivo, feature_names_out="one-to-one")),
            ("escalar", StandardScaler()),
        ]), cola_larga))
    if simetricas:
        pasos.append(("num", Pipeline([
            ("imputar", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
            ("escalar", StandardScaler()),
        ]), simetricas))
    if categoricas:
        pasos.append(("cat", Pipeline([
            ("texto", FunctionTransformer(_a_texto, feature_names_out="one-to-one")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=FRECUENCIA_MINIMA,
                                     sparse_output=False, dtype=np.float32)),
        ]), categoricas))
    return ColumnTransformer(pasos, remainder="drop")


class MLP(nn.Module):
    def __init__(self, entradas, ocultas):
        super().__init__()
        capas, previo = [], entradas
        for h in ocultas:
            capas += [nn.Linear(previo, h), nn.ReLU(), nn.Dropout(DROPOUT)]
            previo = h
        capas.append(nn.Linear(previo, 1))
        self.red = nn.Sequential(*capas)

    def forward(self, x):
        return self.red(x).squeeze(-1)


def _tensor(x):
    return torch.as_tensor(np.asarray(x, dtype=np.float32))


def entrenar_red(x_ent, y_ent, ocultas, *, x_val=None, y_val=None, epocas=EPOCAS_MAX, mostrar_cada=0):
    """Entrena la red. Con validación aplica parada temprana; sin ella entrena ``epocas`` épocas."""
    fijar_semilla()
    escala = float(max(np.mean(y_ent), 1.0))
    red = MLP(x_ent.shape[1], ocultas)
    with torch.no_grad():
        red.red[-1].bias.fill_(float(np.median(y_ent)) / escala)
    opt = torch.optim.AdamW(red.parameters(), lr=TASA, weight_decay=WEIGHT_DECAY)
    perdida = nn.L1Loss()
    xt, yt = _tensor(x_ent), _tensor(np.asarray(y_ent) / escala)
    generador = torch.Generator().manual_seed(SEMILLA)
    historia, mejor, mejor_epoca, mejor_estado, sin_mejora = [], np.inf, 0, None, 0
    for epoca in range(1, epocas + 1):
        red.train()
        orden = torch.randperm(len(xt), generator=generador)
        for i in range(0, len(xt), LOTE):
            idx = orden[i:i + LOTE]
            opt.zero_grad()
            perdida(red(xt[idx]), yt[idx]).backward()
            opt.step()
        if x_val is not None:
            pred = predecir(red, x_val, escala)
            error = mae(y_val, pred)
            historia.append(error)
            if error < mejor - 1e-6:
                mejor, mejor_epoca, mejor_estado, sin_mejora = error, epoca, copy.deepcopy(red.state_dict()), 0
            else:
                sin_mejora += 1
            if mostrar_cada and epoca % mostrar_cada == 0:
                print(f"      época {epoca:3d} · MAE validación {error:.2f} (mejor {mejor:.2f} en época {mejor_epoca})",
                      flush=True)
            if sin_mejora >= PACIENCIA:
                break
    if mejor_estado is not None:
        red.load_state_dict(mejor_estado)
    return red, escala, mejor_epoca, historia


def predecir(red, x, escala):
    red.eval()
    with torch.no_grad():
        return np.maximum(0, red(_tensor(x)).numpy() * escala)


def validar_mlp(datos, horizontes, conjuntos, corte, *, mostrar_progreso=True, mostrar_cada=0):
    particiones, resultados, curvas = [], [], []
    for dias in horizontes:
        y = datos[f"escuchas_{dias}d"]
        folds = particiones_cv(datos, dias, corte)
        for f in folds:
            particiones.append({k: v for k, v in f.items() if not k.startswith("_")})
        for nombre, campos in conjuntos.items():
            m = f"mlp_{nombre}"
            print(f"\n=== Validación MLP · horizonte {dias} d · conjunto «{nombre}» ({len(campos)} variables)", flush=True)
            for f in folds:
                ent, val = f["_entreno"], f["_validacion"]
                if mostrar_progreso:
                    print(f"  Fold {f['fold']}/3 · validación {f['inicio_validacion']} a {f['fin_validacion']} · "
                          f"entreno {f['canciones_entreno']} (última etiqueta {f['ultima_etiqueta_entreno']}) · "
                          f"validación {f['canciones_validacion']}", flush=True)
                pre = construir_preprocesado(campos).fit(datos.loc[ent, campos])
                x_ent = pre.transform(datos.loc[ent, campos])
                x_val = pre.transform(datos.loc[val, campos])
                for arq, ocultas in ARQUITECTURAS.items():
                    red, escala, mejor_epoca, historia = entrenar_red(
                        x_ent, y[ent].to_numpy(), ocultas, x_val=x_val, y_val=y[val].to_numpy(),
                        mostrar_cada=mostrar_cada)
                    error = min(historia)
                    resultados.append({"horizonte_dias": dias, "modelo": m, "fold": f["fold"], "arquitectura": arq,
                                       "mejor_epoca": mejor_epoca, "epocas_ejecutadas": len(historia),
                                       "entradas": x_ent.shape[1], "mae_validacion": error})
                    curvas += [{"horizonte_dias": dias, "modelo": m, "fold": f["fold"], "arquitectura": arq,
                                "epoca": e, "mae_validacion": v} for e, v in enumerate(historia, start=1)]
                    if mostrar_progreso:
                        print(f"    {arq} · AdamW lr {TASA:g} · wd {WEIGHT_DECAY:g} · dropout {DROPOUT:g} · "
                              f"{x_ent.shape[1]} entradas · mejor época {mejor_epoca}/{len(historia)} · "
                              f"MAE validación {error:.2f}", flush=True)
            detalle_parcial = pd.DataFrame(resultados).query("horizonte_dias == @dias and modelo == @m")
            resumen_p, ganadores_p = resumir_cv(detalle_parcial, PARAMETROS)
            imprimir_resumen_cv(resumen_p, ganadores_p, PARAMETROS, dias, m)
    detalle = pd.DataFrame(resultados)
    resumen, ganadores = resumir_cv(detalle, PARAMETROS)
    epocas = detalle.groupby(["horizonte_dias", "modelo", "arquitectura"], as_index=False)["mejor_epoca"].median()
    epocas["epocas_finales"] = epocas["mejor_epoca"].round().astype(int).clip(lower=1)
    ganadores = ganadores.merge(epocas[["horizonte_dias", "modelo", "arquitectura", "epocas_finales"]],
                                on=["horizonte_dias", "modelo", "arquitectura"], how="left")
    return (pd.DataFrame(particiones).drop_duplicates(["horizonte_dias", "fold"]), detalle, resumen, ganadores,
            pd.DataFrame(curvas))


def evaluar_mlp(datos, horizontes, conjuntos, corte, ganadores, *, carpeta_modelos: Path | None = None):
    sel = ganadores.set_index(["horizonte_dias", "modelo"])
    particiones, metricas, predicciones = [], [], []
    for dias in horizontes:
        entreno, prueba = particion_test(datos, dias, corte)
        y = datos[f"escuchas_{dias}d"]
        print(f"\n=== Test · horizonte {dias} d · {entreno.sum()} canciones de entrenamiento / {prueba.sum()} de test",
              flush=True)
        modelos = predicciones_medianas(datos, dias, entreno, prueba)
        for nombre, campos in conjuntos.items():
            m = f"mlp_{nombre}"
            c = sel.loc[(dias, m)]
            arq, epocas = c["arquitectura"], int(c["epocas_finales"])
            print(f"  Reentrenando {m} · arquitectura {arq} · {epocas} épocas (mediana de las mejores épocas en CV)",
                  flush=True)
            pre = construir_preprocesado(campos).fit(datos.loc[entreno, campos])
            x_ent = pre.transform(datos.loc[entreno, campos])
            red, escala, _, _ = entrenar_red(x_ent, y[entreno].to_numpy(), ARQUITECTURAS[arq], epocas=epocas)
            modelos[m] = predecir(red, pre.transform(datos.loc[prueba, campos]), escala)
            if carpeta_modelos is not None:
                carpeta_modelos.mkdir(parents=True, exist_ok=True)
                base = f"pre_release_mlp_{nombre}_{dias}d_{arq}_e{epocas}"
                torch.save({"state_dict": red.state_dict(), "ocultas": ARQUITECTURAS[arq], "entradas": x_ent.shape[1],
                            "escala_objetivo": escala, "dropout": DROPOUT, "campos": list(campos)},
                           carpeta_modelos / f"{base}.pt")
                joblib.dump(pre, carpeta_modelos / f"{base}_preprocesado.joblib")
        for m, pred in modelos.items():
            print(f"  {m} · MAE de test: {mae(y[prueba], pred):.2f} escuchas", flush=True)
        met, pred = metricas_y_predicciones(datos, dias, prueba, modelos)
        metricas.append(met)
        predicciones.append(pred)
        particiones.append({"horizonte_dias": dias, "fecha_corte": corte.date(),
                            "canciones_entreno": int(entreno.sum()), "canciones_prueba": int(prueba.sum())})
    return pd.DataFrame(particiones), pd.concat(metricas, ignore_index=True), pd.concat(predicciones, ignore_index=True)
