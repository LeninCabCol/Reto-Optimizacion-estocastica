"""
Escalabilidad del modelo exacto (MILP) y del recocido: tamaño del problema vs tiempo.

Instancias (definidas en `instancias.py`; ver results/exp_instancias.csv):
  I1 real; I2 y I3 réplicas sintéticas 10× y 100× (NO son datos de Arca; semilla 20261128);
  S1 a S6 subinstancias reales por territorio y por categoría.

Para cada instancia, con el WPI objetivo T de `exp_instancias.csv` (T_experimento), orden
R>V>VS y θ = 10 %:
  * Recocido: 30 semillas (0 a 29) de la cascada completa y de la etapa 1 sola (maximizar R),
    con el tiempo de cada corrida.
  * MILP: cascada completa registrada (estado, tiempo, brecha de cada nivel), salvo I3, donde
    solo se resuelve el nivel 1 con un límite de tiempo y se registra la mejor solución, la
    cota y la brecha (si HiGHS las devuelve).
  * Evaluador: tiempo de construcción y de 1,000 evaluaciones.
Los tiempos se miden de uno en uno, en esta computadora.

Salida: results/exp_escalabilidad.csv (una fila por instancia).

Ejecución: python src/escalabilidad.py [limite_i3_s]    (por omisión, 600 s)
"""

import sys
import time

import numpy as np
import pandas as pd

import exacto
import exacto_registro
import sa
from data import LLAVE_GRUPO, RAIZ, construir_escenarios, leer_csv, validar
from escala import SEMILLA_REPLICAS, replicar, tiempo_evaluador
from evaluate import Evaluador
from instancias import SUBINSTANCIAS, subinstancia
from sa_registro import THETA, lambda_calibrado

RUTA_RESULTADOS = RAIZ / "results"
ORDEN = sa.ORDENES[0]
SEMILLAS = sa.SEMILLAS_EVALUACION
LIMITE_I3_S = 600


def etapa1(ctx, T, lam, semilla):
    """Recocido de una sola etapa (maximizar R); devuelve (R/R0 o nan, tiempo, factible)."""
    t0 = time.time()
    rng = np.random.default_rng(semilla)
    T0, _ = sa.temperatura_inicial(ctx, T, "R", [], lam, rng)
    mejor, f, _, _ = sa.recocido(ctx, T, "R", [], ctx.base, lam, T0, rng)
    return (f if mejor is not None else np.nan), time.time() - t0, mejor is not None


def construir(nombre, esc):
    """Tabla de escenarios de la instancia."""
    if nombre == "I1":
        return esc
    if nombre in ("I2", "I3"):
        return replicar(esc, 10 if nombre == "I2" else 100)
    terr, cat = SUBINSTANCIAS[nombre]
    return subinstancia(esc, terr, cat)


def estadisticos(x, prefijo):
    x = pd.Series(x).dropna()
    if not len(x):
        return {}
    return {f"{prefijo}_media": x.mean(), f"{prefijo}_mejor": x.max(), f"{prefijo}_peor": x.min(),
            f"{prefijo}_desv": x.std(ddof=1) if len(x) > 1 else np.nan}


def fila_instancia(nombre, tipo, esc_tabla, T, lam, milp_completo, limite_i3):
    t0 = time.time()
    ev = Evaluador(esc_tabla)
    t_construir = time.time() - t0
    t_eval = tiempo_evaluador(ev)
    ctx = sa.Contexto(ev)
    fila = {"instancia": nombre, "tipo": tipo, "sintetica": tipo.startswith("sintética"),
            "grupos": ev.G, "escenarios": len(ev.R), "T_pp": T,
            "tiempo_construir_evaluador_s": round(t_construir, 3),
            "tiempo_1000_evaluaciones_s": round(t_eval, 4)}

    # ---- Recocido: cascada completa, 30 semillas ----
    corr = []
    for s in SEMILLAS:
        r = sa.cascada_sa(ctx, T, ORDEN, THETA, lam, s)
        corr.append(r)
    c = pd.DataFrame(corr)
    f = c[c["cumple"]]
    fila.update({"SA_corridas": len(c), "SA_factibles": len(f), "SA_tiempo_medio_s": c["tiempo_s"].mean(),
                 "SA_tiempo_mejor_s": c["tiempo_s"].min(), "SA_tiempo_peor_s": c["tiempo_s"].max(),
                 "SA_evaluaciones": c["evaluaciones"].mean()})
    for col, pre in [("R_sobre_R0", "SA_R"), ("V_sobre_V0", "SA_V"), ("VS", "SA_VS")]:
        fila.update(estadisticos(f[col], pre))

    # ---- Recocido: etapa 1 sola (maximizar R) ----
    e1 = [etapa1(ctx, T, lam, s) for s in SEMILLAS]
    fila.update({"SA1_factibles": sum(e[2] for e in e1), "SA1_tiempo_medio_s": np.mean([e[1] for e in e1]),
                 "SA1_tiempo_mejor_s": np.min([e[1] for e in e1])})
    fila.update(estadisticos([e[0] for e in e1], "SA1_R"))

    # ---- MILP ----
    if milp_completo:
        filas_nivel = []
        res, motivo, t_total = exacto_registro.cascada_registrada(ev, T, ORDEN, filas_nivel)
        fila.update({"MILP_modo": "cascada completa", "MILP_tiempo_total_s": t_total,
                     "MILP_tiempo_nivel1_s": filas_nivel[0]["tiempo_s"],
                     "MILP_milps": len(filas_nivel),
                     "MILP_estado": ";".join(sorted({f["estado"] for f in filas_nivel})),
                     "MILP_brecha_max": max((f["brecha_mip"] or 0.0) for f in filas_nivel),
                     "MILP_R_nivel1_sobre_R0": filas_nivel[0]["valor_nivel"] / ev.R0})
        if res is not None:
            x, meta = res
            v = ev.evaluar(x)
            fila.update({"MILP_R_sobre_R0": float(v["R"][0] / ev.R0), "MILP_V_sobre_V0": float(v["V"][0] / ev.V0),
                         "MILP_VS": float(v["VS"][0]), "MILP_WPI_pp": float(v["WPI"][0])})
            for col, ind in [("R_sobre_R0", "R"), ("V_sobre_V0", "V"), ("VS", "VS")]:
                ref = fila[f"MILP_{col}"]
                fila[f"gap_SA_{ind}_abs_medio_pct"] = float(((ref - f[col]).abs() / abs(ref)).mean() * 100)
            ref1 = fila["MILP_R_nivel1_sobre_R0"]
            fila["gap_SA1_R_abs_medio_pct"] = float(
                ((ref1 - pd.Series([e[0] for e in e1]).dropna()).abs() / abs(ref1)).mean() * 100)
    else:
        x, info = exacto.milp_optimo(ev, T, T + 1, "R", limite=limite_i3, tolerar_limite=True)
        cota = info.get("cota_dual_max_millones")
        R_inc = np.nan if x is None else float(ev.evaluar(x)["R"][0] / ev.R0)
        R_cota = np.nan if cota is None else cota * exacto.ESCALA / ev.R0
        fila.update({"MILP_modo": "solo nivel 1 con límite de tiempo",
                     "MILP_limite_s": limite_i3, "MILP_tiempo_total_s": info["tiempo_s"],
                     "MILP_estado": {0: "óptimo", 1: "límite de tiempo"}.get(info["status"], str(info["status"])),
                     "MILP_status_highs": info["status"],
                     "MILP_llego_al_limite": info["status"] == 1,
                     "MILP_R_nivel1_sobre_R0": R_inc, "MILP_cota_R_sobre_R0": R_cota,
                     "MILP_brecha_reportada": info.get("brecha_mip"),
                     "MILP_hay_solucion_incumbente": x is not None})
        ref = R_inc if not np.isnan(R_inc) else R_cota
        fila["gap_SA1_R_vs_referencia_abs_medio_pct"] = float(
            ((ref - pd.Series([e[0] for e in e1]).dropna()).abs() / abs(ref)).mean() * 100) \
            if not np.isnan(ref) else np.nan
        fila["gap_SA1_R_referencia"] = "mejor solución del MILP" if not np.isnan(R_inc) else "cota superior del MILP"
    print(f"{nombre}: listo ({time.time() - t0:.0f} s)", flush=True)
    return fila


def main():
    limite = float(sys.argv[1]) if len(sys.argv) > 1 else LIMITE_I3_S
    resultados, resumen = leer_csv()
    validar(resultados, resumen)
    esc = construir_escenarios(resultados)
    lam, _ = lambda_calibrado()
    inst = pd.read_csv(RUTA_RESULTADOS / "exp_instancias.csv").set_index("instancia")

    filas = []
    orden_corrida = ["S1_TERR_A", "S5_CAT_A", "S4_TERR_F", "S6_CAT_A_B", "S2_TERR_A_a_C",
                     "S3_TERR_A_a_E", "I1", "I2", "I3"]
    for nombre in orden_corrida:
        tabla = construir(nombre, esc)
        T = int(inst.loc[nombre, "T_experimento"]) if nombre != "I1" else 3
        tipo = inst.loc[nombre, "tipo"]
        filas.append(fila_instancia(nombre, tipo, tabla, T, lam, nombre != "I3", limite))
        pd.DataFrame(filas).to_csv(RUTA_RESULTADOS / "exp_escalabilidad.csv", index=False)
    print(f"Guardado en: {RUTA_RESULTADOS / 'exp_escalabilidad.csv'}")


if __name__ == "__main__":
    main()
