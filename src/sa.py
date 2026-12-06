"""
Recocido simulado por etapas (el método que proponemos).

Cómo funciona:
  * Una solución es el vector de filas x, un escenario por grupo y en el orden de grupos.
  * Un movimiento elige un grupo al azar y cambia su escenario por otro del mismo grupo,
    también al azar. Los acumuladores ΣR, ΣV, Σnum y ΣRM se actualizan en O(1).
  * La cascada va por etapas, una por nivel de la jerarquía. Cada etapa es una búsqueda
    de recocido independiente que arranca del mejor resultado de la anterior:
      Etapa 1: maximizar a (primer indicador)    con penalización de la ventana.
      Etapa 2: maximizar b (segundo indicador)   con a ≥ a_tol.
      Etapa 3: maximizar VS                      con a ≥ a_tol y b ≥ b_tol.
    Dentro de una misma búsqueda no se compara nada con tolerancia.
  * Las restricciones entran con penalización continua (decisión D6):
        Z(x) = f(x) − λ·d(x)
    f(x) es el indicador normalizado de la etapa (R/R0, V/V0 o VS/VS0) y d(x) la
    violación en puntos porcentuales (pp):
        d = max(0, T − WPI, WPI − (T+1))
          + Σ_umbral max(0, (tol − indicador)/base · 100)     (pp equivalentes)
  * Se devuelve la mejor solución factible que se visitó (d ≤ 1e-9). Nunca una infactible.

Calibración (con un procedimiento fijo, no a ojo):
  * λ₀ = 2 × la pendiente máxima de R/R0 frente a WPI entre óptimos exactos consecutivos
    de la cascada exacta (ver `lambda_base`). Se barre λ ∈ {0.5, 1, 2, 5, 10} × λ₀ con
    semillas de calibración (100–104), distintas de las de evaluación (0–29).
  * La temperatura inicial T₀ es la que deja aceptar alrededor de 80 % de los movimientos
    aleatorios (criterio de Metropolis) desde estados uniformes al azar. Se calibra por
    bisección en cada etapa de cada corrida, solo con cantidades internas del recocido.
  * El enfriamiento es geométrico, de T₀ a 1e-3·T₀ en ITER_POR_ETAPA iteraciones.

Ejecución: python src/sa.py   (calibra λ, corre 30 semillas y escribe results/sa_*.csv)
"""

import math
import time

import numpy as np
import pandas as pd

from data import RAIZ, construir_escenarios, leer_csv, validar
from evaluate import Evaluador

RUTA_RESULTADOS = RAIZ / "results"

ORDENES = [("R", "V", "VS"), ("V", "R", "VS")]
THETAS = [0.0, 0.05, 0.10, 0.20]
T_VALORES = [0, 1, 2, 3, 4, 5]
SEMILLAS_EVALUACION = list(range(30))          # 0 a 29
SEMILLAS_CALIBRACION = list(range(100, 105))   # no se repiten con las de evaluación
MULTIPLICADORES_LAMBDA = [0.5, 1.0, 2.0, 5.0, 10.0]

ITER_POR_ETAPA = 100_000       # iteraciones por etapa (presupuesto fijo)
RAZON_T_FINAL = 1e-3           # T_final = T₀ · 1e-3
PROB_ACEPTACION_INICIAL = 0.80 # criterio para T₀
N_ESTADOS_CALIBRACION = 200    # estados uniformes para calibrar T₀
N_MOV_POR_ESTADO = 100         # movimientos por estado para calibrar T₀
RECALCULO_CADA = 5000          # cada tantas iteraciones se recalculan las sumas desde cero para que no se acumule error numérico
TOL_FACTIBLE_PP = 1e-9         # tolerancia de factibilidad (pp)
PASO_TRAYECTORIA = 1000        # cada cuántas iteraciones se anota la trayectoria, si se pide


class Contexto:
    """Datos de la tabla como listas de Python, que en el bucle son más rápidas que los arreglos de numpy."""

    def __init__(self, ev):
        self.ev = ev
        self.R = ev.R.tolist()
        self.V = ev.V.tolist()
        self.N = ev.num.tolist()
        self.RM = ev.RM.tolist()
        self.filas = [f.tolist() for f in ev.filas_por_grupo]
        self.ng = [len(f) for f in self.filas]
        self.G = ev.G
        self.R0, self.V0, self.VS0 = ev.R0, ev.V0, ev.VS0
        self.margen = 0.0   # margen de seguridad (pp) en cada extremo de la ventana de WPI; con 0 se usa la ventana normal [T, T+1]
        es_base = ev.esc["es_base"].to_numpy()
        # Fila del escenario base de cada grupo, de donde arranca la etapa 1
        self.base = [int(f[es_base[f]][0]) for f in ev.filas_por_grupo]


def sumas(ctx, x):
    """Calcula desde cero los acumuladores (ΣR, ΣV, Σnum, ΣRM) de una solución."""
    sR = sV = sN = sRM = 0.0
    for r in x:
        sR += ctx.R[r]
        sV += ctx.V[r]
        sN += ctx.N[r]
        sRM += ctx.RM[r]
    return sR, sV, sN, sRM


def objetivo(ctx, ind, sR, sV, sRM):
    """Indicador normalizado de la etapa: R/R0, V/V0 o VS/VS0."""
    if ind == "R":
        return sR / ctx.R0
    if ind == "V":
        return sV / ctx.V0
    return (sR / sRM) / ctx.VS0


def violacion(ctx, T, sR, sV, sN, thr):
    """
    d(x) en pp: cuánto se viola la ventana de WPI y los umbrales (R ≥ a_tol, V ≥ b_tol).
    La ventana se estrecha ctx.margen pp de cada lado.
    thr: lista de pares (indicador, tol_absoluto) con indicador en {'R', 'V'}.
    """
    W = 100.0 * sN / sR
    d = max(0.0, T + ctx.margen - W, W - (T + 1.0 - ctx.margen))
    for ind, tol in thr:
        if ind == "R":
            d += max(0.0, (tol - sR) / ctx.R0 * 100.0)
        else:
            d += max(0.0, (tol - sV) / ctx.V0 * 100.0)
    return d


def recocido(ctx, T, ind, thr, x0, lam, temp0, rng, iteraciones=ITER_POR_ETAPA,
             trayectoria=None, etapa=None):
    """
    Una etapa de recocido: maximiza Z = f(x) − λ·d(x) a partir de x0.
    Devuelve (mejor_factible_x, mejor_f, x_final, d_final). mejor_factible_x es None si
    ninguna solución visitada cumple la ventana y los umbrales.
    trayectoria: lista opcional. Si se da, cada PASO_TRAYECTORIA iteraciones se le agrega
    (etapa, iteración, temperatura, f actual, mejor f factible, d). Solo anota; no gasta
    números aleatorios y por eso no cambia el resultado.
    """
    M = iteraciones
    # Los números aleatorios se generan antes (un grupo y dos uniformes por iteración)
    gs = rng.integers(0, ctx.G, size=M).tolist()
    us = rng.random(M).tolist()
    ua = rng.random(M).tolist()

    x = list(x0)
    sR, sV, sN, sRM = sumas(ctx, x)
    d = violacion(ctx, T, sR, sV, sN, thr)
    f = objetivo(ctx, ind, sR, sV, sRM)
    Z = f - lam * d

    mejor_x, mejor_f = None, -math.inf
    if d <= TOL_FACTIBLE_PP:
        mejor_x, mejor_f = list(x), f

    alfa = RAZON_T_FINAL ** (1.0 / M)
    temp = temp0
    for k in range(M):
        g = gs[k]
        fila = ctx.filas[g]
        i_old = x[g]
        j = fila[int(us[k] * ctx.ng[g])]             # nuevo escenario del grupo g
        if j != i_old:
            nR = sR - ctx.R[i_old] + ctx.R[j]        # actualización O(1)
            nV = sV - ctx.V[i_old] + ctx.V[j]
            nN = sN - ctx.N[i_old] + ctx.N[j]
            nRM = sRM - ctx.RM[i_old] + ctx.RM[j]
            nd = violacion(ctx, T, nR, nV, nN, thr)
            nf = objetivo(ctx, ind, nR, nV, nRM)
            nZ = nf - lam * nd
            delta = nZ - Z
            if delta >= 0 or ua[k] < math.exp(delta / temp):   # Metropolis
                x[g] = j
                sR, sV, sN, sRM = nR, nV, nN, nRM
                Z, d, f = nZ, nd, nf
                if d <= TOL_FACTIBLE_PP and f > mejor_f:
                    mejor_f = f
                    mejor_x = list(x)
        temp *= alfa
        if trayectoria is not None and (k + 1) % PASO_TRAYECTORIA == 0:
            trayectoria.append((etapa, k + 1, temp, f, mejor_f if mejor_x is not None else math.nan, d))
        if (k + 1) % RECALCULO_CADA == 0:            # para que no se acumule error numérico
            sR, sV, sN, sRM = sumas(ctx, x)
            d = violacion(ctx, T, sR, sV, sN, thr)
            f = objetivo(ctx, ind, sR, sV, sRM)
            Z = f - lam * d
    return mejor_x, mejor_f, x, d


def temperatura_inicial(ctx, T, ind, thr, lam, rng):
    """
    Busca la T₀ con la que se acepta la fracción PROB_ACEPTACION_INICIAL de los movimientos
    aleatorios. Muestrea estados uniformes y movimientos al azar, y hace bisección sobre log10(T₀).
    Devuelve (T₀, evaluaciones que gastó la calibración).
    """
    deltas = []
    for _ in range(N_ESTADOS_CALIBRACION):
        x = [ctx.filas[g][int(rng.integers(ctx.ng[g]))] for g in range(ctx.G)]
        sR, sV, sN, sRM = sumas(ctx, x)
        Z0 = objetivo(ctx, ind, sR, sV, sRM) - lam * violacion(ctx, T, sR, sV, sN, thr)
        for _ in range(N_MOV_POR_ESTADO):
            g = int(rng.integers(ctx.G))
            i_old = x[g]
            j = ctx.filas[g][int(rng.integers(ctx.ng[g]))]
            if j == i_old:
                continue
            nR = sR - ctx.R[i_old] + ctx.R[j]
            nV = sV - ctx.V[i_old] + ctx.V[j]
            nN = sN - ctx.N[i_old] + ctx.N[j]
            nRM = sRM - ctx.RM[i_old] + ctx.RM[j]
            Z1 = objetivo(ctx, ind, nR, nV, nRM) - lam * violacion(ctx, T, nR, nV, nN, thr)
            deltas.append(Z1 - Z0)
    deltas = np.asarray(deltas)
    evaluaciones = N_ESTADOS_CALIBRACION * N_MOV_POR_ESTADO

    def aceptacion(t):
        # Los movimientos que mejoran se aceptan siempre; los que empeoran, con probabilidad exp(Δ/t)
        return float(np.mean(np.where(deltas >= 0, 1.0, np.exp(np.minimum(deltas, 0.0) / t))))

    lo, hi = -10.0, 2.0                              # log10 de T₀
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if aceptacion(10 ** mid) < PROB_ACEPTACION_INICIAL:
            lo = mid
        else:
            hi = mid
    return 10 ** (0.5 * (lo + hi)), evaluaciones


def lambda_base(ruta=None):
    """
    λ₀ = 2 × la pendiente máxima de R/R0 frente a WPI entre óptimos exactos consecutivos
    del máximo de Revenue (archivo max_revenue_exacto.csv).
    """
    ruta = ruta or (RUTA_RESULTADOS / "max_revenue_exacto.csv")
    t = pd.read_csv(ruta).sort_values("WPI_pp").reset_index(drop=True)
    pendientes = (t["R_sobre_R0"].diff() / t["WPI_pp"].diff()).dropna()
    return 2.0 * float(pendientes.max()), float(pendientes.max())


def umbral(valor_optimo, valor_base, theta):
    """a_tol = a* − θ·|a* − a₀|."""
    return valor_optimo - theta * abs(valor_optimo - valor_base)


def cascada_sa(ctx, T, orden, theta, lam, semilla, trayectoria=None):
    """
    Cascada por etapas con recocido. Devuelve un diccionario con la solución final, su
    evaluación y las evaluaciones que se usaron. `trayectoria` es opcional: una lista donde
    se anota la convergencia de cada etapa (ver `recocido`).
    """
    rng = np.random.default_rng(semilla)
    a, b, _ = orden
    base = {"R": ctx.R0, "V": ctx.V0}
    t_inicio = time.time()
    evals = 0

    # Etapa 1: maximizar a, desde la solución base
    T0, ev_cal = temperatura_inicial(ctx, T, a, [], lam, rng)
    evals += ev_cal
    mejor1, f1, x1_final, d1 = recocido(ctx, T, a, [], ctx.base, lam, T0, rng,
                                        trayectoria=trayectoria, etapa=1)
    evals += ITER_POR_ETAPA
    if mejor1 is None:
        return _fallo(ctx, T, orden, theta, x1_final, "etapa 1 sin factible", evals, t_inicio)
    sR1, sV1, _, sRM1 = sumas(ctx, mejor1)
    a_star = sR1 if a == "R" else sV1
    a_tol = umbral(a_star, base[a], theta)

    # Etapa 2: maximizar b con a ≥ a_tol, desde el mejor de la etapa 1
    thr2 = [(a, a_tol)]
    T0, ev_cal = temperatura_inicial(ctx, T, b, thr2, lam, rng)
    evals += ev_cal
    mejor2, f2, x2_final, d2 = recocido(ctx, T, b, thr2, mejor1, lam, T0, rng,
                                        trayectoria=trayectoria, etapa=2)
    evals += ITER_POR_ETAPA
    if mejor2 is None:
        return _fallo(ctx, T, orden, theta, x2_final, "etapa 2 sin factible", evals, t_inicio)
    sR2, sV2, _, _ = sumas(ctx, mejor2)
    b_star = sR2 if b == "R" else sV2
    b_tol = umbral(b_star, base[b], theta)

    # Etapa 3: maximizar VS con a ≥ a_tol y b ≥ b_tol, desde el mejor de la etapa 2
    thr3 = [(a, a_tol), (b, b_tol)]
    T0, ev_cal = temperatura_inicial(ctx, T, "VS", thr3, lam, rng)
    evals += ev_cal
    mejor3, f3, x3_final, d3 = recocido(ctx, T, "VS", thr3, mejor2, lam, T0, rng,
                                        trayectoria=trayectoria, etapa=3)
    evals += ITER_POR_ETAPA
    if mejor3 is None:
        return _fallo(ctx, T, orden, theta, x3_final, "etapa 3 sin factible", evals, t_inicio)

    return _resultado(ctx, T, orden, theta, mejor3, evals, t_inicio, thr3, "")


def _resultado(ctx, T, orden, theta, x, evals, t_inicio, umbrales, aviso):
    """
    Evaluación exacta de la solución final con src/evaluate.py.
    umbrales: lista de (indicador, tol_absoluto) que la solución tiene que cumplir (R o V).
    """
    ev = ctx.ev
    xa = np.asarray(x, dtype=np.int64)
    v = ev.evaluar(xa)
    d_exacta = float(ev.distancia_ventana(v["WPI"][0], T))
    R = float(v["R"][0])
    V = float(v["V"][0])
    cumple_umbrales = True
    for ind, tol in umbrales:
        if ind == "R":
            cumple_umbrales &= R >= tol - 1e-9 * ctx.R0
        else:
            cumple_umbrales &= V >= tol - 1e-9 * ctx.V0
    return {
        "orden": ">".join(orden), "theta_pct": round(100 * theta, 1), "T_pp": T,
        "WPI_pp": float(v["WPI"][0]), "R_sobre_R0": R / ctx.R0, "V_sobre_V0": V / ctx.V0,
        "VS": float(v["VS"][0]), "d_ventana_pp": d_exacta,
        "cumple": bool(d_exacta <= TOL_FACTIBLE_PP and cumple_umbrales),
        "evaluaciones": int(evals), "tiempo_s": round(time.time() - t_inicio, 3),
        "escenarios_ids": ";".join(str(e) for e in ev.a_ids(xa)), "aviso": aviso,
    }


def _fallo(ctx, T, orden, theta, x, motivo, evals, t_inicio):
    """Una etapa no encontró solución factible: se reporta la última solución con su distancia a la ventana."""
    r = _resultado(ctx, T, orden, theta, x, evals, t_inicio, [], motivo)
    r["cumple"] = False
    return r


def calibrar_lambda(ctx, exacta, semillas):
    """
    Barrido de λ = m·λ₀ para m en MULTIPLICADORES_LAMBDA, con R > V > VS y θ = 10 %.
    El criterio se fijó antes de correr: primero la tasa de factibilidad de la cascada
    final y, si empatan, el error absoluto medio de VS contra el exacto (solo en las
    corridas factibles).
    """
    lam0, pendiente = lambda_base()
    filas = []
    for m in MULTIPLICADORES_LAMBDA:
        lam = m * lam0
        for T in T_VALORES:
            for s in semillas:
                r = cascada_sa(ctx, T, ORDENES[0], 0.10, lam, s)
                vs_exacto = exacta[("R>V>VS", 10.0, T)]["VS"]
                filas.append({"multiplicador": m, "lambda": lam, "T_pp": T, "semilla": s,
                              "cumple": r["cumple"], "VS": r["VS"],
                              "error_abs_VS": abs(r["VS"] - vs_exacto) if r["cumple"] else np.nan,
                              "evaluaciones": r["evaluaciones"], "tiempo_s": r["tiempo_s"]})
        print(f"  m={m}: λ={lam:.5f} listo")
    tabla = pd.DataFrame(filas)
    resumen = tabla.groupby("multiplicador").agg(
        lam=("lambda", "first"),
        tasa_factible=("cumple", "mean"),
        error_abs_VS_medio=("error_abs_VS", "mean"),
    ).reset_index()
    elegido = resumen.sort_values(["tasa_factible", "error_abs_VS_medio"],
                                  ascending=[False, True]).iloc[0]
    return tabla, resumen, float(elegido["multiplicador"]), float(elegido["lam"]), lam0, pendiente


def cargar_exacta():
    """Lee la cascada exacta, indexada por (orden, θ en %, T)."""
    c = pd.read_csv(RUTA_RESULTADOS / "cascada_exacta.csv")
    return {(r.orden, float(r.theta_pct), int(r.T_pp)): r._asdict()
            for r in c.itertuples(index=False)}


def main():
    resultados, resumen = leer_csv()
    validar(resultados, resumen)
    esc = construir_escenarios(resultados)
    ev = Evaluador(esc)
    ctx = Contexto(ev)
    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    exacta = cargar_exacta()

    print("Calibración de λ (semillas de calibración", SEMILLAS_CALIBRACION, ")")
    tabla_cal, resumen_cal, mult, lam, lam0, pendiente = calibrar_lambda(
        ctx, exacta, SEMILLAS_CALIBRACION)
    print(f"Pendiente máxima entre óptimos exactos: {pendiente:.6f} por pp; λ₀ = {lam0:.6f}")
    print(resumen_cal.to_string(index=False))
    print(f"Elegido: multiplicador {mult} → λ = {lam:.6f}")
    tabla_cal.to_csv(RUTA_RESULTADOS / "sa_calibracion_lambda_corridas.csv", index=False)
    resumen_cal.to_csv(RUTA_RESULTADOS / "sa_calibracion_lambda.csv", index=False)

    # Corridas de evaluación: 30 semillas × T × orden × θ
    filas = []
    for orden in ORDENES:
        for theta in THETAS:
            for T in T_VALORES:
                for s in SEMILLAS_EVALUACION:
                    r = cascada_sa(ctx, T, orden, theta, lam, s)
                    r["semilla"] = s
                    filas.append(r)
            print(f"  {orden[0]}>{orden[1]} θ={theta}: listo")
    corridas = pd.DataFrame(filas)
    corridas.to_csv(RUTA_RESULTADOS / "sa_corridas.csv", index=False)
    print(f"Corridas: {len(corridas)} (tasa factible global {corridas['cumple'].mean():.3f})")
    print(f"Guardado en: {RUTA_RESULTADOS}")


if __name__ == "__main__":
    main()
