"""
Cascada exacta (MILP) con registro completo de cada nivel.

Reproduce la lógica de `exacto.cascada` pero SIN caché entre cascadas (el tiempo de cada
cascada incluye su nivel 1) y conservando la información del solver en cada MILP:
estado de HiGHS, tiempo, brecha, cota dual, número de variables y de restricciones
efectivas, y el valor del nivel. `exacto.py` no se modifica; se importan sus funciones.

Salidas:
  results/exp_exacto_registro.csv : una fila por MILP (nivel 1, nivel 2 y cada iteración de
                                    Dinkelbach del nivel 3).
  results/exp_exacto_cascada.csv  : una fila por cascada, con la solución final y sus cifras,
                                    el tiempo total y los conteos de productos/categorías
                                    afectados por la recomendación.

Los tiempos se miden de uno en uno (un proceso), en esta computadora.

Ejecución: python src/exacto_registro.py
"""

import time

import numpy as np
import pandas as pd

import exacto
from data import RAIZ, construir_escenarios, leer_csv, validar
from evaluate import Evaluador
from montecarlo import Productos

RUTA_RESULTADOS = RAIZ / "results"

THETA = 0.10
ORDENES = [("R", "V", "VS"), ("V", "R", "VS")]
T_VALORES = [0, 1, 2, 3, 4, 5, 6, 6.5, 7, 7.2]
T_INFACTIBLES = [7.5, 8]          # solo para registrar que el nivel 1 es infactible
TOL_CAMBIO = 1e-9


def resolver_nivel(ev, T, objetivo, minimos, nivel, orden, filas):
    """Un MILP de la cascada; anota su fila en `filas` y devuelve (x, info)."""
    t0 = time.time()
    try:
        x, info = exacto.milp_optimo(ev, T, T + 1, objetivo, minimos)
        estado = "óptimo" if x is not None else "infactible"
    except RuntimeError as e:                       # el solver no concluyó
        x, info, estado = None, {"status": -1, "tiempo_s": round(time.time() - t0, 3),
                                 "cota_dual_max_millones": None, "brecha_mip": None}, \
            f"no concluyó: {e}"
    n_rest = ev.G + 2 + (1 if "R" in (minimos or {}) else 0) + (1 if "V" in (minimos or {}) else 0)
    filas.append({
        "orden": ">".join(orden), "theta_pct": 100 * THETA, "T_pp": T, "nivel": nivel,
        "objetivo": objetivo if isinstance(objetivo, str) else f"VS (Dinkelbach, λ={objetivo[1]:.8f})",
        "estado": estado, "status_highs": info["status"], "tiempo_s": info["tiempo_s"],
        "brecha_mip": info["brecha_mip"], "cota_dual_max_millones": info["cota_dual_max_millones"],
        "mip_rel_gap_solicitada": exacto.MIP_REL_GAP, "limite_tiempo_s": exacto.TIEMPO_LIMITE,
        "variables": len(ev.R), "restricciones_efectivas": n_rest,
        "valor_nivel": None if x is None else (
            exacto.valor(ev, x, objetivo) if isinstance(objetivo, str) else exacto.valor(ev, x, "VS")),
    })
    return x, info


def cascada_registrada(ev, T, orden, filas_nivel):
    """Cascada de tres niveles (sin caché). Devuelve (x final o None, motivo, tiempo total)."""
    a, b, _ = orden
    base = {"R": ev.R0, "V": ev.V0}
    t0 = time.time()

    x1, _ = resolver_nivel(ev, T, a, None, 1, orden, filas_nivel)
    if x1 is None:
        return None, "nivel 1 infactible o no concluyó", time.time() - t0
    a_star = exacto.valor(ev, x1, a)
    a_tol = exacto.umbral(a_star, base[a], THETA)

    minimos2 = {a: a_tol - exacto.HOLGURA_REL * base[a]}
    x2, _ = resolver_nivel(ev, T, b, minimos2, 2, orden, filas_nivel)
    if x2 is None:
        return None, "nivel 2 infactible o no concluyó", time.time() - t0
    b_star = exacto.valor(ev, x2, b)
    b_tol = exacto.umbral(b_star, base[b], THETA)

    minimos3 = {a: a_tol - exacto.HOLGURA_REL * base[a], b: b_tol - exacto.HOLGURA_REL * base[b]}
    x, lam = x2, exacto.valor(ev, x2, "VS")
    for it in range(1, exacto.ITER_MAX_DINKELBACH + 1):          # Dinkelbach del nivel 3
        x_nuevo, _ = resolver_nivel(ev, T, ("VS", lam), minimos3, f"3.{it}", orden, filas_nivel)
        if x_nuevo is None:
            return None, "Dinkelbach infactible o no concluyó", time.time() - t0
        vs_nuevo = exacto.valor(ev, x_nuevo, "VS")
        if vs_nuevo <= lam * (1.0 + 1e-12):
            break
        x, lam = x_nuevo, vs_nuevo
    meta = {"a_star": a_star, "a_tol": a_tol, "b_star": b_star, "b_tol": b_tol, "iter": it}
    return (x, meta), "", time.time() - t0


def afectados(ev, prods, x):
    """Conteos de lo que la recomendación cambia respecto de la situación base."""
    ids = ev.a_ids(x)
    sol = prods.solucion(ids)
    cambia = np.abs(sol.delta) > TOL_CAMBIO
    es_base = ev.esc["es_base"].to_numpy()[x]
    elegidos = ev.esc.iloc[x]
    mover = ~es_base
    movidos = elegidos[mover]
    return {
        "grupos_con_cambio": int(mover.sum()),
        "territorios_afectados": int(movidos["territorio"].nunique()),
        "categorias_afectadas": int(movidos["categoria"].nunique()),
        "productos_total": int(len(sol.delta)),
        "productos_con_cambio_de_precio": int(cambia.sum()),
        "productos_sin_cambio_de_precio": int((~cambia).sum()),
    }


def main():
    resultados, resumen = leer_csv()
    validar(resultados, resumen)
    esc = construir_escenarios(resultados)
    ev = Evaluador(esc)
    prods = Productos(resultados, esc)
    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)

    filas_nivel, filas_cascada = [], []
    t_global = time.time()
    for orden in ORDENES:
        for T in T_VALORES + T_INFACTIBLES:
            n_antes = len(filas_nivel)
            res, motivo, t_total = cascada_registrada(ev, T, orden, filas_nivel)
            suma_milp = sum(f["tiempo_s"] for f in filas_nivel[n_antes:])
            fila = {"orden": ">".join(orden), "theta_pct": 100 * THETA, "T_pp": T,
                    "tiempo_total_s": round(t_total, 3), "tiempo_solver_s": round(suma_milp, 3),
                    "milps_resueltos": len(filas_nivel) - n_antes}
            if res is None:
                fila.update({"cumple": False, "aviso": motivo})
                print(f"{fila['orden']} T={T}: {motivo} ({t_total:.1f} s)")
            else:
                x, meta = res
                v = ev.evaluar(x)
                d = float(ev.distancia_ventana(v["WPI"][0], T))
                fila.update({
                    "R_sobre_R0": float(v["R"][0] / ev.R0), "V_sobre_V0": float(v["V"][0] / ev.V0),
                    "VS": float(v["VS"][0]), "WPI_pp": float(v["WPI"][0]), "d_ventana_pp": d,
                    "cumple": d <= exacto.TOL_VENTANA_PP,
                    "a_star": meta["a_star"], "a_tol": meta["a_tol"],
                    "b_star": meta["b_star"], "b_tol": meta["b_tol"],
                    "dinkelbach_iter": meta["iter"],
                    "escenarios_ids": ";".join(str(e) for e in ev.a_ids(x)), "aviso": "",
                })
                fila.update(afectados(ev, prods, x))
                print(f"{fila['orden']} T={T}: R/R0={fila['R_sobre_R0']:.5f} V/V0="
                      f"{fila['V_sobre_V0']:.5f} VS={fila['VS']:.5f} WPI={fila['WPI_pp']:.5f} "
                      f"total {t_total:.1f} s (solver {suma_milp:.1f} s)", flush=True)
            filas_cascada.append(fila)
    pd.DataFrame(filas_nivel).to_csv(RUTA_RESULTADOS / "exp_exacto_registro.csv", index=False)
    pd.DataFrame(filas_cascada).to_csv(RUTA_RESULTADOS / "exp_exacto_cascada.csv", index=False)
    print(f"Tiempo total de la corrida: {time.time() - t_global:.1f} s")
    print(f"Guardado en: {RUTA_RESULTADOS}")


if __name__ == "__main__":
    main()
