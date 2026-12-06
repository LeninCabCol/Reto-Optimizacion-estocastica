"""
Solución exacta de referencia (la "hoja de respuestas"), con el método jerárquico.

Resuelve la cascada con MILP (HiGHS, vía scipy.optimize.milp):

  Nivel 1: maximizar el primer indicador (a)    con la ventana de WPI [T, T+1]
  Nivel 2: maximizar el segundo indicador (b)   con a(x) ≥ a_tol
  Nivel 3: maximizar Value Share                con a(x) ≥ a_tol y b(x) ≥ b_tol

  a_tol = a* − θ·|a* − a₀|       (θ = tolerancia; a₀ = valor de la solución base)

Órdenes de prioridad: R>V>VS (el principal) y V>R>VS (para comparar). Sin ponderaciones.

Decisiones de implementación:
  * mip_rel_gap = 1e-9. Con el valor por defecto de HiGHS (1e-4) no queda garantizada
    la optimalidad exacta.
  * Dentro del MILP los montos van en millones de MXN, por estabilidad numérica.
  * Los umbrales a_tol y b_tol se relajan con una holgura de 1e-9 relativa a la base. Así la
    solución del nivel anterior sigue siendo factible con θ = 0 y el redondeo no produce
    falsas infactibilidades. La verificación final usa los valores exactos.
  * VS = R/RM es un cociente, así que se maximiza con Dinkelbach sobre MILPs lineales
    (maximizar R − λ·RM, con λ = VS de la solución actual) hasta que VS ya no mejora.
  * Cada solución final se vuelve a evaluar con el evaluador exacto (src/evaluate.py).

Ejecución: python src/exacto.py   (escribe results/cascada_exacta.csv y max_revenue_exacto.csv)
"""

import time

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

from data import RAIZ, construir_escenarios, leer_csv, validar
from evaluate import Evaluador

RUTA_RESULTADOS = RAIZ / "results"

T_VALORES = [0, 1, 2, 3, 4, 5]                      # WPI objetivo (pp)
THETAS = [0.0, 0.05, 0.10, 0.20]                    # valores de θ para la sensibilidad (el caso base es 10 %)
ORDENES = [("R", "V", "VS"), ("V", "R", "VS")]      # prioridades de la cascada

ESCALA = 1e6            # términos monetarios en millones de MXN dentro del MILP
MIP_REL_GAP = 1e-9      # brecha relativa del MILP (optimalidad exacta)
TIEMPO_LIMITE = 600     # segundos por MILP
HOLGURA_REL = 1e-9      # holgura relativa de los umbrales (ver el docstring de arriba)
TOL_VENTANA_PP = 1e-9   # tolerancia de la ventana al verificar (pp)
ITER_MAX_DINKELBACH = 100

# Máximo de Revenue exacto por T según un cálculo anterior (R/R0, V/V0, WPI, VS).
# Solo sirven para comparar; no entran al cálculo.
REFERENCIA_MAX_R = {
    0: (1.00975, 0.99630, 0.996, 0.60249),
    1: (1.01524, 0.99133, 2.000, 0.60300),
    2: (1.01851, 0.98587, 3.000, 0.60296),
    3: (1.02067, 0.97500, 4.000, 0.60171),
    4: (1.02115, 0.97110, 4.517, 0.60114),
    5: (1.02087, 0.96425, 5.000, 0.60001),
}


# MILP general de selección (un escenario por grupo)
def milp_optimo(ev, L, U, objetivo, minimos=None, limite=None, tolerar_limite=False):
    """
    Maximiza `objetivo` sujeto a:
      - un escenario por grupo;
      - L ≤ WPI(x) ≤ U (en pp);
      - R(x) ≥ minimos['R'] y/o V(x) ≥ minimos['V'] (si se dan).

    objetivo: 'R', 'V', o ('VS', λ) para maximizar R − λ·RM (iteración de Dinkelbach).

    limite: segundos máximos (por defecto TIEMPO_LIMITE).
    tolerar_limite: si es True, cuando se acaba el tiempo devuelve la mejor solución
    que haya encontrado (puede ser None) y la cota dual de HiGHS en info. La usa la
    prueba de escala. En la cascada exacta se deja en False, y cualquier estado sin
    conclusión lanza un error.

    Devuelve (x, info). x es un arreglo de filas de la tabla, o None si el solver
    declara infactible o no encontró solución. info es un diccionario con el estado,
    el tiempo y, si HiGHS los da, la cota dual y la brecha.
    """
    minimos = minimos or {}
    G, N = ev.G, len(ev.R)
    Rm = ev.R / ESCALA
    Vm = ev.V / ESCALA
    numm = ev.num / ESCALA
    RMm = ev.RM / ESCALA
    idx = np.arange(N)

    # Filas de la matriz: 0..G-1 son "un escenario por grupo"; G es el límite inferior de
    # la ventana; G+1, el superior; G+2, la cota de Revenue y G+3, la de Volume.
    filas = np.concatenate([ev.g, np.full(N, G), np.full(N, G + 1),
                            np.full(N, G + 2), np.full(N, G + 3)])
    cols = np.concatenate([idx, idx, idx, idx, idx])
    vals = np.concatenate([np.ones(N),
                           numm - (L / 100.0) * Rm,     # 100·num − L·R ≥ 0
                           numm - (U / 100.0) * Rm,     # 100·num − U·R ≤ 0
                           Rm,
                           Vm])
    A = csr_matrix((vals, (filas, cols)), shape=(G + 4, N))

    inf = np.inf
    lb = np.concatenate([np.ones(G), [0.0, -inf],
                         [minimos.get("R", -inf) / ESCALA],
                         [minimos.get("V", -inf) / ESCALA]])
    ub = np.concatenate([np.ones(G), [inf, 0.0], [inf], [inf]])

    if objetivo == "R":
        c = -Rm
    elif objetivo == "V":
        c = -Vm
    else:
        _, lam = objetivo
        c = -(Rm - lam * RMm)

    t0 = time.time()
    res = milp(c,
               constraints=LinearConstraint(A, lb, ub),
               integrality=np.ones(N),
               bounds=Bounds(0, 1),
               options={"time_limit": limite or TIEMPO_LIMITE, "mip_rel_gap": MIP_REL_GAP})
    tiempo = time.time() - t0
    # HiGHS minimiza c = −R en millones de MXN, así que su cota dual se invierte para
    # tener una cota superior del máximo (objetivos R o V; scipy ≥ 1.9).
    cota_dual = getattr(res, "mip_dual_bound", None)
    info = {"status": int(res.status), "tiempo_s": round(tiempo, 3),
            "cota_dual_max_millones": None if cota_dual is None else float(-cota_dual),
            "brecha_mip": getattr(res, "mip_gap", None)}

    if res.status == 2:
        return None, info
    if res.status == 1 and tolerar_limite:
        if res.x is None:
            return None, info
        return np.array([f[np.argmax(res.x[f])] for f in ev.filas_por_grupo], dtype=np.int64), info
    if res.status != 0 or res.x is None:
        raise RuntimeError(f"MILP no concluyó (status {res.status}): {res.message}")

    x = np.array([f[np.argmax(res.x[f])] for f in ev.filas_por_grupo], dtype=np.int64)
    return x, info


# Utilidades exactas
def valor(ev, x, indicador):
    """Valor de un indicador ('R', 'V', 'VS' o 'WPI') en la solución x, con el evaluador exacto."""
    return float(ev.evaluar(x)[indicador][0])


def distancia_ventana_exacta(ev, x, T):
    """d(x) = max(0, T − WPI, WPI − (T+1)) en pp, con el evaluador exacto."""
    return float(ev.distancia_ventana(valor(ev, x, "WPI"), T))


def umbral(valor_optimo, valor_base, theta):
    """a_tol = a* − θ·|a* − a₀|."""
    return valor_optimo - theta * abs(valor_optimo - valor_base)


def maximizar_vs(ev, T, minimos, x_inicial):
    """
    Maximiza VS(x) con Dinkelbach sobre MILPs lineales.
    x_inicial tiene que ser factible; es el punto de partida.
    Devuelve (x, vs, iteraciones).
    """
    x = x_inicial
    lam = valor(ev, x, "VS")
    for it in range(1, ITER_MAX_DINKELBACH + 1):
        x_nuevo, info = milp_optimo(ev, T, T + 1, ("VS", lam), minimos)
        if x_nuevo is None:
            raise RuntimeError("Dinkelbach de VS: el MILP declara infactible un punto que es factible.")
        vs_nuevo = valor(ev, x_nuevo, "VS")
        if vs_nuevo <= lam * (1.0 + 1e-12):   # ya no mejora, se termina
            return x, lam, it
        x, lam = x_nuevo, vs_nuevo
    raise RuntimeError("Dinkelbach de VS no convergió.")


# Cascada
def cascada(ev, T, orden, theta, cache):
    """
    Corre la cascada para un WPI objetivo T, un orden de prioridad y una θ.
    `cache` guarda los máximos del primer nivel, que no dependen de θ.
    """
    a, b, _ = orden
    base = {"R": ev.R0, "V": ev.V0}
    t0 = time.time()

    # Nivel 1: solo depende de a y de T, por eso se guarda en la caché
    if (a, T) not in cache:
        x1, info1 = milp_optimo(ev, T, T + 1, a)
        if x1 is None:
            raise RuntimeError(f"Nivel 1 infactible para T={T}.")
        cache[(a, T)] = (x1, info1)
    x1, info1 = cache[(a, T)]
    a_star = valor(ev, x1, a)
    a_tol = umbral(a_star, base[a], theta)

    # Nivel 2
    minimos2 = {a: a_tol - HOLGURA_REL * base[a]}
    x2, info2 = milp_optimo(ev, T, T + 1, b, minimos2)
    if x2 is None:
        raise RuntimeError(f"Nivel 2 infactible para T={T}, θ={theta}.")
    b_star = valor(ev, x2, b)
    b_tol = umbral(b_star, base[b], theta)

    # Nivel 3: VS con las dos cotas
    minimos3 = {a: a_tol - HOLGURA_REL * base[a], b: b_tol - HOLGURA_REL * base[b]}
    x3, vs_final, iters = maximizar_vs(ev, T, minimos3, x2)

    d = distancia_ventana_exacta(ev, x3, T)
    v = ev.evaluar(x3)
    ok_a = float(v[a][0]) >= a_tol - HOLGURA_REL * base[a] - 1e-6 * base[a]
    ok_b = float(v[b][0]) >= b_tol - HOLGURA_REL * base[b] - 1e-6 * base[b]
    return {
        "orden": ">".join(orden),
        "theta_pct": round(100 * theta, 1),
        "T_pp": T,
        "a_star": a_star, "a_tol": a_tol,
        "b_star": b_star, "b_tol": b_tol,
        "R_sobre_R0": float(v["R"][0] / ev.R0),
        "V_sobre_V0": float(v["V"][0] / ev.V0),
        "VS": float(v["VS"][0]),
        "WPI_pp": float(v["WPI"][0]),
        "d_ventana_pp": d,
        "cumple_ventana": d <= TOL_VENTANA_PP,
        "cumple_a_tol": bool(ok_a),
        "cumple_b_tol": bool(ok_b),
        "dinkelbach_iter": iters,
        "tiempo_s": round(time.time() - t0, 2),
        "escenarios_ids": ";".join(str(e) for e in ev.a_ids(x3)),
    }


def maximo_nivel1(ev, T, indicador):
    """Máximo exacto de un indicador con la ventana [T, T+1] (el nivel 1 de la cascada)."""
    x, info = milp_optimo(ev, T, T + 1, indicador)
    return x, valor(ev, x, indicador) if x is not None else None


def main():
    resultados, resumen = leer_csv()
    validar(resultados, resumen)
    esc = construir_escenarios(resultados)
    ev = Evaluador(esc)
    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    print(f"R0 = {ev.R0:,.2f}  V0 = {ev.V0:,.2f}  VS0 = {ev.VS0:.5f}")

    # Máximo de Revenue por T, contra los valores del cálculo anterior
    filas_ref = []
    cumple_ref = True
    for T in T_VALORES:
        x, _ = maximo_nivel1(ev, T, "R")
        v = ev.evaluar(x)
        obt = (float(v["R"][0] / ev.R0), float(v["V"][0] / ev.V0),
               float(v["WPI"][0]), float(v["VS"][0]))
        ref = REFERENCIA_MAX_R[T]
        # R/R0, V/V0 y VS con tolerancia relativa de 1e-4; el WPI, en pp con 1e-3
        ok = (abs(obt[0] - ref[0]) <= 1e-4 * ref[0] and abs(obt[1] - ref[1]) <= 1e-4 * ref[1]
              and abs(obt[2] - ref[2]) <= 1e-3 and abs(obt[3] - ref[3]) <= 1e-4 * ref[3])
        cumple_ref = cumple_ref and ok
        filas_ref.append({"T_pp": T, "R_sobre_R0": obt[0], "V_sobre_V0": obt[1],
                          "WPI_pp": obt[2], "VS": obt[3],
                          "ref_R_sobre_R0": ref[0], "ref_V_sobre_V0": ref[1],
                          "ref_WPI_pp": ref[2], "ref_VS": ref[3], "coincide": ok,
                          "escenarios_ids": ";".join(str(e) for e in ev.a_ids(x))})
        print(f"Máx. Revenue T={T}: R/R0={obt[0]:.5f} V/V0={obt[1]:.5f} "
              f"WPI={obt[2]:.6f} VS={obt[3]:.5f}  coincide ref={ok}")
    pd.DataFrame(filas_ref).to_csv(RUTA_RESULTADOS / "max_revenue_exacto.csv", index=False)

    # Ejemplo con T=3: máximo V con R/R0 ≥ 1.02013
    x_ej, _ = milp_optimo(ev, 3, 4, "V", {"R": 1.02013 * ev.R0})
    print(f"Ejemplo T=3 (R/R0 ≥ 1.02013): V/V0 = {valor(ev, x_ej, 'V') / ev.V0:.5f} "
          f"(referencia: 0.980)")

    # Cascada: 2 órdenes × 4 θ × 6 T
    cache = {}
    filas = []
    for orden in ORDENES:
        for theta in THETAS:
            for T in T_VALORES:
                fila = cascada(ev, T, orden, theta, cache)
                filas.append(fila)
                print(f"{fila['orden']:>8} θ={fila['theta_pct']:>4}% T={T}: "
                      f"R/R0={fila['R_sobre_R0']:.5f} V/V0={fila['V_sobre_V0']:.5f} "
                      f"VS={fila['VS']:.5f} WPI={fila['WPI_pp']:.5f} "
                      f"d={fila['d_ventana_pp']:.2e} ({fila['tiempo_s']} s)")
    tabla = pd.DataFrame(filas)
    tabla.to_csv(RUTA_RESULTADOS / "cascada_exacta.csv", index=False)

    # Resumen de las comprobaciones
    print("\nCriterios:")
    print("  Solución dentro de la ventana (exacto, 1e-9 pp):", bool(tabla["cumple_ventana"].all()))
    print("  Umbrales de nivel respetados:", bool(tabla["cumple_a_tol"].all() and tabla["cumple_b_tol"].all()))
    print("  Máx. Revenue coincide con los valores de referencia:", cumple_ref)
    print(f"Guardado en: {RUTA_RESULTADOS}")


if __name__ == "__main__":
    main()
