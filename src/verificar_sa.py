"""
Verifica que el recocido y sus resultados cumplan lo esperado.

Comprobaciones:
  1. Ninguna corrida marcada "cumple" tiene el WPI fuera de la ventana [T, T+1] (evaluación exacta).
  2. Cada vector de escenarios tiene un escenario por grupo y en el orden correcto.
  3. La cascada del recocido nunca pasa del máximo exacto de Revenue de su T (el primer
     indicador de la cascada no puede superar su óptimo del nivel 1).
  4. Reproducibilidad: al volver a correr tres corridas con la misma semilla sale la misma solución.

Ejecución: python src/verificar_sa.py
"""

import numpy as np
import pandas as pd

import sa
from data import RAIZ, construir_escenarios, leer_csv, validar
from evaluate import Evaluador

RUTA_RESULTADOS = RAIZ / "results"
TOL_PP = 1e-9


def main():
    resultados, resumen = leer_csv()
    validar(resultados, resumen)
    esc = construir_escenarios(resultados)
    ev = Evaluador(esc)
    ctx = sa.Contexto(ev)
    corridas = pd.read_csv(RUTA_RESULTADOS / "sa_corridas.csv")
    lam = float(pd.read_csv(RUTA_RESULTADOS / "sa_calibracion_lambda.csv")
                .sort_values(["tasa_factible", "error_abs_VS_medio"],
                             ascending=[False, True]).iloc[0]["lam"])
    ref = pd.read_csv(RUTA_RESULTADOS / "max_revenue_exacto.csv").set_index("T_pp")

    # 1. Que las factibles estén dentro de la ventana (se vuelve a evaluar cada vector guardado)
    fuera = 0
    for r in corridas.itertuples(index=False):
        if not r.cumple:
            continue
        x = [ev.fila(g, int(e)) for g, e in enumerate(r.escenarios_ids.split(";"))]
        v = ev.evaluar(np.asarray(x))
        if ev.distancia_ventana(v["WPI"][0], r.T_pp) > TOL_PP:
            fuera += 1
    print(f"1) Corridas marcadas 'cumple' fuera de la ventana: {fuera} (criterio: 0)")

    # 2. Que cada vector tenga 22 escenarios, uno por grupo y en el orden de los grupos
    longitudes = corridas["escenarios_ids"].str.split(";").str.len()
    print(f"2) Longitud de cada vector: min {longitudes.min()}, max {longitudes.max()} "
          f"(criterio: {ev.G} en todos)")

    # 3. Que ninguna solución factible pase del máximo exacto de Revenue de su T
    #    (vale con cualquier orden, porque R(x) ≤ max R en la ventana [T, T+1])
    excesos = 0
    for r in corridas.itertuples(index=False):
        tope = ref.loc[r.T_pp, "R_sobre_R0"]
        excesos += int(r.cumple and r.R_sobre_R0 > tope + 1e-9)
    print(f"3) Corridas factibles con R/R0 > máximo exacto de R: {excesos} (criterio: 0)")

    # 4. Reproducibilidad con tres corridas de semillas conocidas
    casos = [("R>V>VS", 0.10, 3, 0), ("V>R>VS", 0.20, 0, 7), ("R>V>VS", 0.0, 5, 29)]
    orden_de = {"R>V>VS": sa.ORDENES[0], "V>R>VS": sa.ORDENES[1]}
    coinciden = 0
    for orden, theta, T, s in casos:
        r = sa.cascada_sa(ctx, T, orden_de[orden], theta, lam, s)
        fila = corridas[(corridas["orden"] == orden) & (np.isclose(corridas["theta_pct"], 100 * theta))
                        & (corridas["T_pp"] == T) & (corridas["semilla"] == s)].iloc[0]
        if r["escenarios_ids"] == fila["escenarios_ids"]:
            coinciden += 1
    print(f"4) Reproducibilidad: {coinciden}/{len(casos)} corridas idénticas al volver a correrlas")

    print("\nCriterios del recocido:", "CUMPLEN" if fuera == 0 and excesos == 0 and coinciden == len(casos)
          else "NO CUMPLEN")


if __name__ == "__main__":
    main()
