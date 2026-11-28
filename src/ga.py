"""
Algoritmo genético base (línea base de comparación).

Corresponde a la solución base del PDF: un individuo es un vector de escenarios (uno por
grupo), el objetivo es maximizar Revenue y la restricción del WPI se maneja con
PENALIZACIÓN BINARIA: un individuo fuera de la ventana [T, T+1] recibe aptitud −1
(peor que cualquier factible, cuya aptitud es R/R0 ≈ 1). No hay penalización continua
ni cascada: solo se optimiza R.

Operadores (decisiones de diseño, documentadas):
  * Población P = 200, generaciones 1000 → 200,200 evaluaciones por corrida
    (del mismo orden que las ~360,000 evaluaciones de cada cascada SA).
  * Selección por torneo de tamaño 3.
  * Cruce uniforme entre parejas, con probabilidad 0.9.
  * Mutación: cada gen se reemplaza por un escenario aleatorio de su grupo con prob. 1/G.
  * Elitismo: el mejor individuo de la generación pasa a la siguiente.
  * Inicialización uniforme por grupo (la misma distribución que el muestreo de Monte Carlo).

Se evalúa con el mismo evaluador exacto (src/evaluate.py) que el resto del proyecto.

Ejecución: python src/ga.py   (30 semillas por T; escribe results/ga_corridas.csv)
"""

import time

import numpy as np
import pandas as pd

from data import RAIZ, construir_escenarios, leer_csv, validar
from evaluate import Evaluador

RUTA_RESULTADOS = RAIZ / "results"

T_VALORES = [0, 1, 2, 3, 4, 5]
SEMILLAS = list(range(30))
POBLACION = 200
GENERACIONES = 1000
TAMANO_TORNEO = 3
PROB_CRUCE = 0.9
TOL_FACTIBLE_PP = 1e-9


def algoritmo_genetico(ev, T, semilla, poblacion=POBLACION, generaciones=GENERACIONES):
    """
    Maximiza Revenue con penalización binaria del WPI.
    Devuelve un diccionario con la mejor solución factible encontrada (o la de menor
    distancia si no hubo factibles), el número de evaluaciones y el tiempo.
    """
    rng = np.random.default_rng(semilla)
    G = ev.G
    p_mut = 1.0 / G
    t0 = time.time()

    def al_azar(n):
        # n individuos con un escenario uniforme por grupo
        return np.stack([f[rng.integers(0, len(f), n)] for f in ev.filas_por_grupo], axis=1)

    pop = al_azar(poblacion)
    evals = 0
    mejor_x, mejor_R = None, -np.inf
    mejor_d_x, mejor_d = None, np.inf      # respaldo si no hay factibles
    fila_idx = np.arange(poblacion)

    for gen in range(generaciones + 1):
        v = ev.evaluar(pop)
        evals += poblacion
        d = ev.distancia_ventana(v["WPI"], T)
        feas = d <= TOL_FACTIBLE_PP
        # Penalización binaria: factible → R/R0; infactible → −1
        aptitud = np.where(feas, v["R"] / ev.R0, -1.0)

        # Registro del mejor factible visto hasta ahora
        if feas.any():
            i = int(np.argmax(np.where(feas, v["R"], -np.inf)))
            if v["R"][i] > mejor_R:
                mejor_R = float(v["R"][i])
                mejor_x = pop[i].copy()
        j = int(np.argmin(d))
        if d[j] < mejor_d:
            mejor_d, mejor_d_x = float(d[j]), pop[j].copy()

        if gen == generaciones:
            break

        # Elitismo
        elite = pop[int(np.argmax(aptitud))].copy()

        # Selección por torneo
        competidores = rng.integers(0, poblacion, size=(poblacion, TAMANO_TORNEO))
        ganadores = competidores[fila_idx, np.argmax(aptitud[competidores], axis=1)]
        padres = pop[ganadores]

        # Cruce uniforme entre parejas (0,1), (2,3), …
        madres, parejas = padres[0::2], padres[1::2]
        mascara = rng.random(madres.shape) < 0.5
        hijo1 = np.where(mascara, madres, parejas)
        hijo2 = np.where(mascara, parejas, madres)
        cruza = rng.random(len(madres)) < PROB_CRUCE
        hijo1[~cruza] = madres[~cruza]
        hijo2[~cruza] = parejas[~cruza]
        hijos = np.empty_like(pop)
        hijos[0::2], hijos[1::2] = hijo1, hijo2

        # Mutación: genes reemplazados por un escenario aleatorio de su grupo
        mut = rng.random(hijos.shape) < p_mut
        nuevos = al_azar(poblacion)
        hijos = np.where(mut, nuevos, hijos)

        hijos[0] = elite
        pop = hijos

    tiempo = time.time() - t0
    if mejor_x is not None:
        return {"x": mejor_x, "cumple": True, "evaluaciones": evals, "tiempo_s": tiempo,
                "distancia_pp": 0.0}
    return {"x": mejor_d_x, "cumple": False, "evaluaciones": evals, "tiempo_s": tiempo,
            "distancia_pp": mejor_d}


def main():
    resultados, resumen = leer_csv()
    validar(resultados, resumen)
    ev = Evaluador(construir_escenarios(resultados))
    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)

    filas = []
    for T in T_VALORES:
        for s in SEMILLAS:
            r = algoritmo_genetico(ev, T, s)
            v = ev.evaluar(r["x"])
            filas.append({
                "T_pp": T, "semilla": s, "cumple": r["cumple"],
                "distancia_pp": r["distancia_pp"],
                "WPI_pp": float(v["WPI"][0]), "R_sobre_R0": float(v["R"][0] / ev.R0),
                "V_sobre_V0": float(v["V"][0] / ev.V0), "VS": float(v["VS"][0]),
                "evaluaciones": r["evaluaciones"], "tiempo_s": round(r["tiempo_s"], 3),
                "escenarios_ids": ";".join(str(e) for e in ev.a_ids(r["x"])),
            })
        print(f"T={T}: factibles {sum(f['cumple'] for f in filas if f['T_pp'] == T)}/30")
    tabla = pd.DataFrame(filas)
    tabla.to_csv(RUTA_RESULTADOS / "ga_corridas.csv", index=False)
    print(f"Guardado en: {RUTA_RESULTADOS / 'ga_corridas.csv'}")


if __name__ == "__main__":
    main()
