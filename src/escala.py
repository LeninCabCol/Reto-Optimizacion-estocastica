"""
Prueba de escala (grupos replicados 10× y 100× con datos SINTÉTICOS).

Qué se mide (no se afirma escalabilidad sin medirla):
  * Tiempo de construcción del evaluador y de 1,000 evaluaciones vectorizadas.
  * Recocido (una etapa: maximizar R, con la misma ventana T = 3 %) con presupuesto fijo
    de ITER_POR_ETAPA iteraciones y con 10× ese presupuesto: tiempo y calidad.
  * MILP de la misma etapa (scipy milp / HiGHS) con límite de tiempo de 300 s: estado,
    mejor solución encontrada, cota dual de HiGHS y tiempo.

Datos sintéticos: cada réplica r copia los 22 grupos reales, multiplicando R, V, num, RM
y las bases por un factor u_{r,g} ~ Uniforme(0.9, 1.1) (semilla fija). Así el problema
conserva la estructura de WPI (δ) pero cambia el tamaño y los valores. NO son datos de Arca.

Ejecución: python src/escala.py   (escribe results/escala_resultados.csv)
"""

import time

import numpy as np
import pandas as pd

import exacto
import sa
from data import RAIZ, construir_escenarios, leer_csv, validar
from evaluate import Evaluador

RUTA_RESULTADOS = RAIZ / "results"
SEMILLA_REPLICAS = 20261128
REPLICAS = [1, 10, 100]
T_PRUEBA = 3
TIEMPO_LIMITE_MILP = 300
SEMILLA_SA = 0
N_EVAL_PRUEBA = 1000
COLUMNAS_ESCALABLES = ["R", "V", "num", "RM", "R0_g", "V0_g", "RM0_g"]
_CACHE_MILP = {}   # resultado del MILP por número de réplicas (evita repetirlo)


def replicar(esc, k, semilla=SEMILLA_REPLICAS):
    """
    Devuelve una tabla con k réplicas de los grupos. Los grupos de la réplica r se numeran
    r·G … r·G + G−1; cada réplica usa factores de escala propios por grupo (sintéticos).
    """
    rng = np.random.default_rng(semilla)
    G = int(esc["g"].max()) + 1
    u = rng.uniform(0.9, 1.1, size=(k, G))
    partes = []
    for r in range(k):
        parte = esc.copy()
        factor = u[r, parte["g"].to_numpy()]
        for col in COLUMNAS_ESCALABLES:
            parte[col] = parte[col].to_numpy() * factor
        parte["g"] = parte["g"] + r * G
        partes.append(parte)
    return pd.concat(partes, ignore_index=True)


def tiempo_evaluador(ev, n=N_EVAL_PRUEBA, semilla=0):
    """Tiempo de n evaluaciones vectorizadas de soluciones uniformes al azar."""
    rng = np.random.default_rng(semilla)
    X = np.stack([f[rng.integers(0, len(f), n)] for f in ev.filas_por_grupo], axis=1)
    t0 = time.time()
    ev.evaluar(X)
    return time.time() - t0


def fila_prueba(esc, k, lam, iteraciones_mult):
    """Mide una réplica k: evaluador, recocido de una etapa y MILP de la misma etapa."""
    t0 = time.time()
    tabla = esc if k == 1 else replicar(esc, k)
    ev = Evaluador(tabla)
    t_construccion = time.time() - t0
    t_eval = tiempo_evaluador(ev)
    ctx = sa.Contexto(ev)

    # ---- Recocido, una etapa: maximizar R con la ventana T ----
    rng = np.random.default_rng(SEMILLA_SA)
    iteraciones = sa.ITER_POR_ETAPA * iteraciones_mult
    t1 = time.time()
    T0, ev_cal = sa.temperatura_inicial(ctx, T_PRUEBA, "R", [], lam, rng)
    t_cal = time.time() - t1
    t2 = time.time()
    mejor, f, _, _ = sa.recocido(ctx, T_PRUEBA, "R", [], ctx.base, lam, T0, rng,
                                 iteraciones=iteraciones)
    t_sa = time.time() - t2
    if mejor is None:
        R_sa, cumple_sa = np.nan, False
    else:
        v = ev.evaluar(np.asarray(mejor, dtype=np.int64))
        R_sa, cumple_sa = float(v["R"][0] / ev.R0), bool(ev.distancia_ventana(v["WPI"][0], T_PRUEBA) <= 1e-9)

    # ---- MILP de la misma etapa, con límite de tiempo (se resuelve una vez por réplica) ----
    if k not in _CACHE_MILP:
        _CACHE_MILP[k] = exacto.milp_optimo(ev, T_PRUEBA, T_PRUEBA + 1, "R",
                                            limite=TIEMPO_LIMITE_MILP, tolerar_limite=True)
    x_m, info = _CACHE_MILP[k]
    R_milp = np.nan if x_m is None else float(ev.evaluar(x_m)["R"][0] / ev.R0)
    cota_dual = info.get("cota_dual_max_millones")
    cota_R = np.nan if cota_dual is None else cota_dual * exacto.ESCALA / ev.R0

    gap_vs_primal = (R_milp - R_sa) / R_milp if (not np.isnan(R_milp) and not np.isnan(R_sa)) else np.nan
    gap_vs_cota = (cota_R - R_sa) / cota_R if (not np.isnan(cota_R) and not np.isnan(R_sa)) else np.nan

    return {
        "replicas": k, "grupos": ev.G, "escenarios": len(ev.R),
        "iteraciones_SA": iteraciones,
        "tiempo_construir_evaluador_s": round(t_construccion, 3),
        "tiempo_1000_evaluaciones_s": round(t_eval, 4),
        "tiempo_T0_calibracion_s": round(t_cal, 3),
        "tiempo_SA_etapa_s": round(t_sa, 3),
        "R_sobre_R0_SA": R_sa, "factible_SA": cumple_sa,
        "milp_status": info["status"], "tiempo_MILP_s": info["tiempo_s"],
        "R_sobre_R0_MILP": R_milp, "cota_superior_R_sobre_R0_MILP": cota_R,
        "brecha_SA_vs_MILP": gap_vs_primal, "brecha_SA_vs_cota_superior": gap_vs_cota,
    }


def main():
    resultados, resumen = leer_csv()
    validar(resultados, resumen)
    esc = construir_escenarios(resultados)
    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)

    lam = float(pd.read_csv(RUTA_RESULTADOS / "sa_calibracion_lambda.csv")
                 .sort_values(["tasa_factible", "error_abs_VS_medio"],
                              ascending=[False, True]).iloc[0]["lam"])
    print(f"λ calibrado usado: {lam:.6f}; T de prueba = {T_PRUEBA} %")

    filas = []
    for k in REPLICAS:
        for mult in [1, 10]:
            r = fila_prueba(esc, k, lam, mult)
            filas.append(r)
            print(f"réplicas={k:>3} grupos={r['grupos']:>5} escenarios={r['escenarios']:>7} "
                  f"iter×{mult}: SA R/R0={r['R_sobre_R0_SA']:.5f} (t={r['tiempo_SA_etapa_s']} s) "
                  f"| MILP {r['milp_status']} R/R0={r['R_sobre_R0_MILP']:.5f} "
                  f"cota={r['cota_superior_R_sobre_R0_MILP']:.5f} (t={r['tiempo_MILP_s']} s) "
                  f"| brecha SA-MILP={r['brecha_SA_vs_MILP']:.2e}")
    pd.DataFrame(filas).to_csv(RUTA_RESULTADOS / "escala_resultados.csv", index=False)
    print(f"Guardado en: {RUTA_RESULTADOS / 'escala_resultados.csv'}")


if __name__ == "__main__":
    main()
