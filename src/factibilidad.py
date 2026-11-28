"""
Factibilidad exacta de la ventana de WPI (Entregable 2, método jerárquico).

Una solución x (un escenario por grupo) es factible para el WPI objetivo T si
    T ≤ WPI(x) ≤ T + 1          (tolerancia numérica 1e-9 pp)

Qué hace este módulo:
  1. WPI máximo y mínimo exactos por Dinkelbach (la suma es separable por grupo).
  2. Para cada T en {0, 0.5, …, 8}: ¿existe solución factible? Se resuelve con un MILP
     de factibilidad (scipy.optimize.milp, HiGHS).
  3. Si no hay factible: distancia mínima d*(T) a la ventana. Se calcula por bisección
     sobre el ancho de la ventana expandida [T − d, T + 1 + d]: "existe x con
     d(x) ≤ d" es monotónico en d, y el MILP de cada iteración es lineal. Es la misma
     información que el MILP con variables de holgura, pero exacta en puntos
     porcentuales (ver nota en el reporte).
  4. Comportamiento si no hay factible: se devuelve la solución de menor distancia
     (desempate: mayor Revenue) y se marca con un aviso explícito.

Linealización usada en el MILP (decisión: WPI en pp, ventana [L, U]):
    100·Σ_s x·num  ≥ L·Σ_s x·R    ⇔   Σ x·(num − L/100·R) ≥ 0
    100·Σ_s x·num  ≤ U·Σ_s x·R    ⇔   Σ x·(num − U/100·R) ≤ 0
Por la estructura separable, con un escenario por grupo, cada fila del MILP es lineal.

Ejecución: python src/factibilidad.py   (escribe results/factibilidad_ventana.csv y wpi_extremos.csv)
"""

from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

from data import construir_escenarios, leer_csv, validar, RAIZ
from evaluate import Evaluador

RUTA_RESULTADOS = RAIZ / "results"

# Valores de T a evaluar
VALORES_T = [i * 0.5 for i in range(17)]          # 0, 0.5, …, 8
TOL_FACTIBLE = 1e-9                                 # tolerancia numérica (pp)
ESCALA_MILLONES = 1e6                               # filas del MILP en millones de MXN
TIEMPO_LIMITE_MILP = 600                            # segundos por MILP
ANCHO_D_MAX = 10.0                                  # cota superior para la bisección (pp)
TOL_BISECCION = 1e-7                                # precisión de d*(T) en pp


# ----------------------------------------------------------------------
# 1. WPI máximo y mínimo (Dinkelbach)
# ----------------------------------------------------------------------
def wpi_extremo(ev, maximizar=True, max_iter=200):
    """
    Dinkelbach para max (o min) de num(x)/R(x) con x separable por grupo.
    En cada iteración, para cada grupo se elige el escenario que maximiza (o minimiza)
    num − λ·R, y λ se actualiza con el cociente de la solución resultante.
    Termina cuando λ deja de cambiar.
    """
    signo = 1.0 if maximizar else -1.0
    lam = 0.0
    x = None
    for _ in range(max_iter):
        puntaje = signo * (ev.num - lam * ev.R)
        x_nuevo = np.array([filas[np.argmax(puntaje[filas])] for filas in ev.filas_por_grupo],
                           dtype=np.int64)
        lam_nuevo = ev.num[x_nuevo].sum() / ev.R[x_nuevo].sum()
        x = x_nuevo
        if abs(lam_nuevo - lam) <= 1e-14 * max(1.0, abs(lam)):
            lam = lam_nuevo
            break
        lam = lam_nuevo
    return x, 100.0 * lam


# ----------------------------------------------------------------------
# 2. MILP de la ventana
# ----------------------------------------------------------------------
def resolver_ventana(ev, L, U, maximizar_R=False):
    """
    Busca x (un escenario por grupo) con L ≤ WPI(x) ≤ U (en pp).
    Si maximizar_R=True, entre las factibles devuelve la de mayor Revenue.

    Devuelve (x, status) donde x es None si no hay solución factible.
    status: "factible" o "infactible". Cualquier otro estado del solver lanza error.
    """
    G, N = ev.G, len(ev.R)
    R = ev.R / ESCALA_MILLONES
    num = ev.num / ESCALA_MILLONES
    idx = np.arange(N)

    # Filas 0..G-1: un escenario por grupo.  Fila G: ventana inferior.  Fila G+1: superior.
    filas = np.concatenate([ev.g, np.full(N, G), np.full(N, G + 1)])
    cols = np.concatenate([idx, idx, idx])
    vals = np.concatenate([np.ones(N),
                           num - (L / 100.0) * R,
                           num - (U / 100.0) * R])
    A = csr_matrix((vals, (filas, cols)), shape=(G + 2, N))

    inf = np.inf
    lb = np.concatenate([np.ones(G), [0.0, -inf]])
    ub = np.concatenate([np.ones(G), [inf, 0.0]])
    c = -R if maximizar_R else np.zeros(N)

    res = milp(c,
               constraints=LinearConstraint(A, lb, ub),
               integrality=np.ones(N),
               bounds=Bounds(0, 1),
               options={"time_limit": TIEMPO_LIMITE_MILP})

    if res.status == 2:                      # infeasible
        return None, "infactible"
    if res.status != 0 or res.x is None:     # time limit u otro: no concluyente
        raise RuntimeError(f"MILP no concluyó para ventana [{L}, {U}]: {res.message}")

    x = np.array([filas_g[np.argmax(res.x[filas_g])] for filas_g in ev.filas_por_grupo],
                 dtype=np.int64)
    return x, "factible"


def es_factible(ev, T, d=0.0):
    """¿Existe x con WPI(x) dentro de [T − d, T + 1 + d]?"""
    _, estado = resolver_ventana(ev, T - d, T + 1.0 + d)
    return estado == "factible"


def distancia_minima(ev, T):
    """
    d*(T) = min_x d(x), con d(x) = max(0, T − WPI(x), WPI(x) − (T+1)).
    Si T es factible, d* = 0. Si no, bisección sobre d (ver docstring del módulo).
    Devuelve (d*, d_hi) donde d_hi es un valor factible y d_hi − d* ≤ TOL_BISECCION.
    """
    if es_factible(ev, T, 0.0):
        return 0.0, 0.0
    lo, hi = 0.0, ANCHO_D_MAX
    if not es_factible(ev, T, hi):
        raise RuntimeError(f"Con d={hi} aún no hay factible para T={T}: subir ANCHO_D_MAX.")
    while hi - lo > TOL_BISECCION:
        medio = 0.5 * (lo + hi)
        if es_factible(ev, T, medio):
            hi = medio
        else:
            lo = medio
    return lo, hi


# ----------------------------------------------------------------------
# 3. Tabla de factibilidad y comportamiento si no hay solución
# ----------------------------------------------------------------------
def formatear_ids(ev, x):
    return ";".join(str(e) for e in ev.a_ids(x))


def evaluar_x(ev, x, T):
    """Indicadores exactos de x y distancia a la ventana [T, T+1]."""
    v = ev.evaluar(x)
    wpi = float(v["WPI"][0])
    d = float(ev.distancia_ventana(wpi, T))
    return {
        "WPI_obtenido": wpi,
        "R_sobre_R0": float(v["R"][0] / ev.R0),
        "V_sobre_V0": float(v["V"][0] / ev.V0),
        "VS": float(v["VS"][0]),
        "distancia_pp": d,
        "cumple": d <= TOL_FACTIBLE,
    }


def tabla_factibilidad(ev):
    filas = []
    for T in VALORES_T:
        t0 = time.time()
        d_star, d_hi = distancia_minima(ev, T)
        if d_star == 0.0:
            x, _ = resolver_ventana(ev, T, T + 1.0)
            aviso = ""
        else:
            # Sin factible: menor distancia, desempate por mayor Revenue
            x, _ = resolver_ventana(ev, T - d_hi, T + 1.0 + d_hi, maximizar_R=True)
            aviso = ("NO HAY SOLUCIÓN FACTIBLE para este WPI objetivo. Se reporta la "
                     "solución de menor distancia a la ventana (desempate: mayor Revenue).")
        info = evaluar_x(ev, x, T)
        filas.append({
            "T_pp": T,
            "factible": d_star == 0.0,
            "d_star_pp": d_star,
            **info,
            "escenarios_ids": formatear_ids(ev, x),
            "aviso": aviso,
            "tiempo_s": round(time.time() - t0, 2),
        })
        print(f"T={T:>4}: factible={d_star == 0.0!s:<5} d*={d_star:.7f} pp  "
              f"WPI={info['WPI_obtenido']:.5f}  R/R0={info['R_sobre_R0']:.5f}  "
              f"cumple={info['cumple']}  ({filas[-1]['tiempo_s']} s)")
    return pd.DataFrame(filas)


def main():
    resultados, resumen = leer_csv()
    validar(resultados, resumen)
    esc = construir_escenarios(resultados)
    ev = Evaluador(esc)

    # ---- WPI extremos ----
    x_max, wpi_max = wpi_extremo(ev, maximizar=True)
    x_min, wpi_min = wpi_extremo(ev, maximizar=False)
    print(f"WPI máximo exacto (Dinkelbach): {wpi_max:.4f} %  (esperado ~ 7.236 %)")
    print(f"WPI mínimo exacto (Dinkelbach): {wpi_min:.4f} %  (esperado = 0)")
    print("  x del WPI máximo:", formatear_ids(ev, x_max))
    print("  x del WPI mínimo:", formatear_ids(ev, x_min))

    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"extremo": "max", "WPI_pp": wpi_max, "escenarios_ids": formatear_ids(ev, x_max)},
        {"extremo": "min", "WPI_pp": wpi_min, "escenarios_ids": formatear_ids(ev, x_min)},
    ]).to_csv(RUTA_RESULTADOS / "wpi_extremos.csv", index=False)

    # ---- Factibilidad por T ----
    print("\nFactibilidad por WPI objetivo T (ventana [T, T+1]):")
    tabla = tabla_factibilidad(ev)
    tabla.to_csv(RUTA_RESULTADOS / "factibilidad_ventana.csv", index=False)

    # ---- Verificación independiente de d*(T) por encima del WPI máximo ----
    # Si T > WPI_max, la solución más cercana a la ventana es la de WPI máximo,
    # así que d*(T) = T − WPI_max exactamente. Comparamos con la bisección.
    arriba = tabla["T_pp"] > wpi_max
    d_analitica = (tabla.loc[arriba, "T_pp"] - wpi_max)
    error_bisec = float(np.max(np.abs(tabla.loc[arriba, "d_star_pp"] - d_analitica)))
    print(f"Comprobación analítica de d*(T) para T > WPI_max: error máximo {error_bisec:.2e} pp")

    # ---- Criterios de aceptación ----
    fact = dict(zip(tabla["T_pp"], tabla["factible"]))
    cumple = (abs(wpi_max - 7.236) < 0.001
              and error_bisec < 1e-6
              and abs(wpi_min) < 1e-9
              and fact[6.0] and fact[7.0] and not fact[8.0]
              and bool(tabla.loc[tabla["factible"], "cumple"].all()))
    print("\nACEPTACION:", "CUMPLE" if cumple else "NO CUMPLE")
    print(f"Guardado en: {RUTA_RESULTADOS}")


if __name__ == "__main__":
    main()
