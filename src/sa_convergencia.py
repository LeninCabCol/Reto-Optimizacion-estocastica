"""
Trayectoria de convergencia del recocido simulado por etapas.

Corre la cascada guardando la trayectoria (cada 1,000 iteraciones: la temperatura, el valor
actual del indicador de la etapa y el mejor valor factible hasta ese punto) para el orden
R>V>VS, θ = 10 %, T ∈ {3, 5} y las semillas 0 a 29. Anotar la trayectoria no gasta números
aleatorios, así que las soluciones finales tienen que ser las mismas de `exp_sa_corridas.csv`.

Salida: results/exp_sa_convergencia.csv
  columnas: orden, T_pp, semilla, etapa, iteracion, temperatura, f_actual,
            f_mejor_factible, d_pp
  (en la etapa 1, f es R/R0; en la etapa 2, V/V0; en la etapa 3, VS/VS0).

Ejecución: python src/sa_convergencia.py
"""

import numpy as np
import pandas as pd

import sa
from data import RAIZ, construir_escenarios, leer_csv, validar
from evaluate import Evaluador
from sa_registro import THETA, lambda_calibrado

RUTA_RESULTADOS = RAIZ / "results"
ORDEN = sa.ORDENES[0]
T_VALORES = [3, 5]
SEMILLAS = sa.SEMILLAS_EVALUACION


def main():
    resultados, resumen = leer_csv()
    validar(resultados, resumen)
    ev = Evaluador(construir_escenarios(resultados))
    ctx = sa.Contexto(ev)
    lam, _ = lambda_calibrado()

    filas, finales = [], []
    for T in T_VALORES:
        for s in SEMILLAS:
            tray = []
            r = sa.cascada_sa(ctx, T, ORDEN, THETA, lam, s, trayectoria=tray)
            finales.append({"T_pp": T, "semilla": s, "escenarios_ids": r["escenarios_ids"]})
            for etapa, it, temp, f, mejor, d in tray:
                filas.append({"orden": ">".join(ORDEN), "T_pp": T, "semilla": s, "etapa": etapa,
                              "iteracion": it, "temperatura": temp, "f_actual": f,
                              "f_mejor_factible": mejor, "d_pp": d})
        print(f"T={T}: {len(SEMILLAS)} semillas listas", flush=True)
    tabla = pd.DataFrame(filas)
    tabla.to_csv(RUTA_RESULTADOS / "exp_sa_convergencia.csv", index=False)
    pd.DataFrame(finales).to_csv(RUTA_RESULTADOS / "exp_sa_convergencia_finales.csv", index=False)
    print(f"Filas: {len(tabla)}")
    print(f"Guardado en: {RUTA_RESULTADOS}")


if __name__ == "__main__":
    main()
