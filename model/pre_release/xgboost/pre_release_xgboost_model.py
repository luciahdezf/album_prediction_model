"""XGBoost pre-release con el mismo protocolo temporal que CatBoost.

Objetivo de entrenamiento: ``reg:absoluteerror`` (MAE), igual que ``loss_function="MAE"`` en CatBoost.
Categóricas: soporte nativo de XGBoost (``enable_categorical=True``). Las categorías se fijan con el
entrenamiento de cada fold; las de menos de ``FRECUENCIA_MINIMA`` canciones y las nuevas se agrupan
en ``__otras__``. Ausentes: XGBoost aprende en cada división hacia qué rama van (sparsity-aware split
finding, Chen y Guestrin, 2016), así que no se imputan.
"""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from pre_release_comun import (
    CATEGORICAS, SEMILLA, mae, metricas_y_predicciones, particion_test, particiones_cv,
    predicciones_medianas, resumir_cv, imprimir_resumen_cv,
)

PROFUNDIDADES = (4, 6)
TASAS_APRENDIZAJE = (0.05, 0.10)
ARBOLES = (200, 400)
FRECUENCIA_MINIMA = 10
PARAMETROS = ["max_depth", "learning_rate", "n_estimators"]
OTRAS = "__otras__"


class PreprocesadoXGBoost:
    """Ajustado solo con entrenamiento: fija categorías y orden de columnas."""

    def __init__(self, campos, frecuencia_minima=FRECUENCIA_MINIMA):
        self.campos = list(campos)
        self.categoricas = [c for c in self.campos if c in CATEGORICAS]
        self.frecuencia_minima = frecuencia_minima

    def fit(self, x: pd.DataFrame):
        self.categorias_ = {}
        for c in self.categoricas:
            texto = x[c].astype("string").fillna("sin_dato")
            cuenta = texto.value_counts()
            self.categorias_[c] = sorted(cuenta[cuenta >= self.frecuencia_minima].index) + [OTRAS]
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        x = x[self.campos].copy()
        for c in self.categoricas:
            texto = x[c].astype("string").fillna("sin_dato")
            texto = texto.where(texto.isin(self.categorias_[c]), OTRAS)
            x[c] = pd.Categorical(texto.astype(str), categories=self.categorias_[c])
        return x


def _modelo(max_depth, learning_rate, n_estimators):
    return XGBRegressor(
        objective="reg:absoluteerror", tree_method="hist", enable_categorical=True,
        max_depth=max_depth, learning_rate=learning_rate, n_estimators=n_estimators,
        random_state=SEMILLA, n_jobs=4,
    )


def _ajustar(x_ent, y_ent, campos, **params):
    pre = PreprocesadoXGBoost(campos).fit(x_ent)
    modelo = _modelo(**params).fit(pre.transform(x_ent), y_ent)
    return pre, modelo


def validar_xgboost(datos, horizontes, conjuntos, corte, *, mostrar_progreso=True):
    """Búsqueda pequeña (2 profundidades × 2 tasas × 200/400 árboles) en tres bloques temporales."""
    particiones, resultados = [], []
    for dias in horizontes:
        y = datos[f"escuchas_{dias}d"]
        folds = particiones_cv(datos, dias, corte)
        for f in folds:
            particiones.append({k: v for k, v in f.items() if not k.startswith("_")})
        for nombre, campos in conjuntos.items():
            modelo_nombre = f"xgboost_{nombre}"
            print(f"\n=== Validación XGBoost · horizonte {dias} d · conjunto «{nombre}» ({len(campos)} variables)",
                  flush=True)
            for f in folds:
                ent, val = f["_entreno"], f["_validacion"]
                if mostrar_progreso:
                    print(f"  Fold {f['fold']}/3 · validación {f['inicio_validacion']} a {f['fin_validacion']} · "
                          f"entreno {f['canciones_entreno']} (última etiqueta {f['ultima_etiqueta_entreno']}) · "
                          f"validación {f['canciones_validacion']}", flush=True)
                y_val = y[val].to_numpy()
                for prof, tasa in product(PROFUNDIDADES, TASAS_APRENDIZAJE):
                    pre, modelo = _ajustar(datos.loc[ent], y[ent], campos, max_depth=prof,
                                           learning_rate=tasa, n_estimators=max(ARBOLES))
                    x_val = pre.transform(datos.loc[val])
                    textos = []
                    for n in ARBOLES:
                        pred = np.maximum(0, modelo.predict(x_val, iteration_range=(0, n)))
                        error = mae(y_val, pred)
                        textos.append(f"{n} árboles → {error:.2f}")
                        resultados.append({"horizonte_dias": dias, "modelo": modelo_nombre, "fold": f["fold"],
                                           "max_depth": prof, "learning_rate": tasa, "n_estimators": n,
                                           "mae_validacion": error})
                    if mostrar_progreso:
                        print(f"    profundidad {prof} · tasa {tasa:g} · MAE validación: {' · '.join(textos)}",
                              flush=True)
            detalle_parcial = pd.DataFrame(resultados).query("horizonte_dias == @dias and modelo == @modelo_nombre")
            resumen_p, ganadores_p = resumir_cv(detalle_parcial, PARAMETROS)
            imprimir_resumen_cv(resumen_p, ganadores_p, PARAMETROS, dias, modelo_nombre)
    detalle = pd.DataFrame(resultados)
    resumen, ganadores = resumir_cv(detalle, PARAMETROS)
    return pd.DataFrame(particiones).drop_duplicates(["horizonte_dias", "fold"]), detalle, resumen, ganadores


def nombre_modelo(variante, dias, prof, tasa, arboles):
    return f"pre_release_xgboost_{variante}_{dias}d_d{prof}_lr{f'{tasa:g}'.replace('.', 'p')}_n{arboles}"


def evaluar_xgboost(datos, horizontes, conjuntos, corte, ganadores, *, carpeta_modelos: Path | None = None):
    """Reentrena con todo el histórico elegible y evalúa una sola vez en test."""
    sel = ganadores.set_index(["horizonte_dias", "modelo"])
    particiones, metricas, predicciones = [], [], []
    for dias in horizontes:
        entreno, prueba = particion_test(datos, dias, corte)
        y = datos[f"escuchas_{dias}d"]
        print(f"\n=== Test · horizonte {dias} d · {entreno.sum()} canciones de entrenamiento / {prueba.sum()} de test",
              flush=True)
        modelos = predicciones_medianas(datos, dias, entreno, prueba)
        for nombre, campos in conjuntos.items():
            m = f"xgboost_{nombre}"
            c = sel.loc[(dias, m)]
            prof, tasa, n = int(c["max_depth"]), float(c["learning_rate"]), int(c["n_estimators"])
            print(f"  Reentrenando {m} · profundidad {prof} · tasa {tasa:g} · {n} árboles", flush=True)
            pre, modelo = _ajustar(datos.loc[entreno], y[entreno], campos, max_depth=prof,
                                   learning_rate=tasa, n_estimators=n)
            modelos[m] = np.maximum(0, modelo.predict(pre.transform(datos.loc[prueba])))
            if carpeta_modelos is not None:
                carpeta_modelos.mkdir(parents=True, exist_ok=True)
                base = nombre_modelo(nombre, dias, prof, tasa, n)
                modelo.save_model(carpeta_modelos / f"{base}.json")
                joblib.dump(pre, carpeta_modelos / f"{base}_preprocesado.joblib")
        for m, pred in modelos.items():
            print(f"  {m} · MAE de test: {mae(y[prueba], pred):.2f} escuchas", flush=True)
        met, pred = metricas_y_predicciones(datos, dias, prueba, modelos)
        metricas.append(met)
        predicciones.append(pred)
        particiones.append({"horizonte_dias": dias, "fecha_corte": corte.date(),
                            "canciones_entreno": int(entreno.sum()), "canciones_prueba": int(prueba.sum())})
    return pd.DataFrame(particiones), pd.concat(metricas, ignore_index=True), pd.concat(predicciones, ignore_index=True)
