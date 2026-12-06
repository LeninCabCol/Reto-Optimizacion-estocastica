"""
Algoritmo genético de referencia (la solución base del PDF), con el mismo protocolo que el recocido.

Corre `ga.algoritmo_genetico` (maximiza Revenue con penalización binaria del WPI) con las
semillas 0 a 29 para cada WPI objetivo T y mide el tiempo de cada corrida, una a la vez.
Con T de 0 a 5 las soluciones tienen que coincidir con `results/ga_corridas.csv`, porque
la semilla es la misma.

Salidas:
  results/exp_ga_corridas.csv     una fila por corrida.
  results/exp_ga_parametros.csv   parámetros del algoritmo genético.

Ejecución: python src/ga_registro.py
"""

import pandas as pd

import ga
from data import RAIZ, construir_escenarios, leer_csv, validar
from evaluate import Evaluador

RUTA_RESULTADOS = RAIZ / "results"
T_VALORES = [0, 1, 2, 3, 4, 5, 6, 7, 7.5]
SEMILLAS = ga.SEMILLAS


def main():
    resultados, resumen = leer_csv()
    validar(resultados, resumen)
    ev = Evaluador(construir_escenarios(resultados))

    filas = []
    for T in T_VALORES:
        for s in SEMILLAS:
            r = ga.algoritmo_genetico(ev, T, s)
            v = ev.evaluar(r["x"])
            filas.append({
                "T_pp": T, "semilla": s, "cumple": r["cumple"], "distancia_pp": r["distancia_pp"],
                "WPI_pp": float(v["WPI"][0]), "R_sobre_R0": float(v["R"][0] / ev.R0),
                "V_sobre_V0": float(v["V"][0] / ev.V0), "VS": float(v["VS"][0]),
                "evaluaciones": r["evaluaciones"], "tiempo_s": round(r["tiempo_s"], 3),
                "escenarios_ids": ";".join(str(e) for e in ev.a_ids(r["x"])),
            })
        sub = [f for f in filas if f["T_pp"] == T]
        print(f"T={T}: factibles {sum(f['cumple'] for f in sub)}/{len(sub)}, "
              f"tiempo medio {sum(f['tiempo_s'] for f in sub) / len(sub):.2f} s", flush=True)
    pd.DataFrame(filas).to_csv(RUTA_RESULTADOS / "exp_ga_corridas.csv", index=False)

    parametros = [
        ("método", "algoritmo genético base (solución base del PDF; solo maximiza Revenue)"),
        ("población", ga.POBLACION), ("generaciones", ga.GENERACIONES),
        ("evaluaciones_por_corrida", ga.POBLACION * (ga.GENERACIONES + 1)),
        ("criterio_de_paro", "número fijo de generaciones"),
        ("selección", f"torneo de tamaño {ga.TAMANO_TORNEO}"),
        ("probabilidad_de_cruce", ga.PROB_CRUCE), ("cruce", "uniforme entre parejas"),
        ("probabilidad_de_mutación", "1/G por gen (G = 22 grupos)"),
        ("elitismo", "el mejor individuo pasa a la siguiente generación"),
        ("manejo_del_WPI", "penalización binaria: individuo fuera de [T, T+1] recibe aptitud −1"),
        ("inicialización", "escenario uniforme por grupo"),
        ("semillas", f"{SEMILLAS[0]} a {SEMILLAS[-1]} (30 semillas)"),
        ("T_valores_pp", ", ".join(str(t) for t in T_VALORES)),
    ]
    pd.DataFrame(parametros, columns=["parametro", "valor"]).to_csv(
        RUTA_RESULTADOS / "exp_ga_parametros.csv", index=False)
    print(f"Guardado en: {RUTA_RESULTADOS}")


if __name__ == "__main__":
    main()
