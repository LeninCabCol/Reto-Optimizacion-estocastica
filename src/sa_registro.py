"""
Experimentos con el recocido simulado por etapas: 30 ejecuciones independientes por caso.

Para cada orden de prioridad (R>V>VS y V>R>VS), θ = 10 % y cada WPI objetivo T, corre la
cascada con las semillas 0 a 29, las mismas de `sa_corridas.csv`. Con una semilla dada el
recocido da siempre lo mismo, así que las soluciones tienen que coincidir con las que ya se
validaron. Los tiempos se miden de uno en uno y sin guardar trayectorias.

Salidas:
  results/exp_sa_corridas.csv    una fila por corrida.
  results/exp_sa_resumen.csv     por (orden, T): mejor, peor, media, mediana, desviación y
                                 coeficiente de variación de R/R0, V/V0 y VS; % factible;
                                 WPI promedio; tiempo promedio y mejor; y gap frente al
                                 exacto (results/exp_exacto_cascada.csv) por indicador.
  results/exp_sa_parametros.csv  parámetros del recocido.

Como el resultado tiene varios indicadores, "mejor" y "peor" se deciden en orden
lexicográfico según la prioridad (primero el indicador del nivel 1, luego el del nivel 2 y
al final VS), entre las corridas factibles. La media se reporta siempre.

Gap por indicador: |Z_exacto − Z_recocido| / |Z_exacto| × 100 (valor absoluto) y la versión
firmada (Z_exacto − Z_recocido)/|Z_exacto| × 100, donde un valor positivo quiere decir que
el recocido queda por debajo del exacto (igual que en el Entregable 2).

Ejecución: python src/sa_registro.py
"""

import time

import numpy as np
import pandas as pd

import sa
from data import RAIZ, construir_escenarios, leer_csv, validar
from evaluate import Evaluador

RUTA_RESULTADOS = RAIZ / "results"
THETA = 0.10
T_VALORES = [0, 1, 2, 3, 4, 5, 6, 6.5, 7, 7.2, 7.5]
SEMILLAS = sa.SEMILLAS_EVALUACION
INDICADORES = {"R": "R_sobre_R0", "V": "V_sobre_V0", "VS": "VS"}


def lambda_calibrado():
    """λ que salió de la calibración (con el mismo criterio de `sa.main`)."""
    t = pd.read_csv(RUTA_RESULTADOS / "sa_calibracion_lambda.csv")
    elegido = t.sort_values(["tasa_factible", "error_abs_VS_medio"],
                            ascending=[False, True]).iloc[0]
    return float(elegido["lam"]), float(elegido["multiplicador"])


def correr(ctx, lam):
    filas = []
    for orden in sa.ORDENES:
        for T in T_VALORES:
            for s in SEMILLAS:
                r = sa.cascada_sa(ctx, T, orden, THETA, lam, s)
                r["semilla"] = s
                filas.append(r)
            sub = [f for f in filas if f["orden"] == ">".join(orden) and f["T_pp"] == T]
            print(f"{'>'.join(orden)} T={T}: factibles {sum(f['cumple'] for f in sub)}/"
                  f"{len(sub)}, tiempo medio {np.mean([f['tiempo_s'] for f in sub]):.2f} s",
                  flush=True)
    return pd.DataFrame(filas)


def orden_lexicografico(df, orden):
    """Índices de mejor a peor según la jerarquía del orden de prioridad."""
    a, b = orden.split(">")[0], orden.split(">")[1]
    cols = [INDICADORES[a], INDICADORES[b], "VS"]
    return df.sort_values(cols, ascending=False).index


def resumen(corridas, exacta):
    """Tabla resumen por (orden, T)."""
    filas = []
    for (orden, T), g in corridas.groupby(["orden", "T_pp"], sort=False):
        fact = g[g["cumple"]]
        fila = {"orden": orden, "T_pp": T, "theta_pct": 100 * THETA, "corridas": len(g),
                "corridas_factibles": len(fact), "pct_factible": 100 * len(fact) / len(g),
                "WPI_medio_pp": fact["WPI_pp"].mean() if len(fact) else np.nan,
                "evaluaciones": g["evaluaciones"].mean(),
                "tiempo_medio_s": g["tiempo_s"].mean(), "tiempo_mejor_s": g["tiempo_s"].min(),
                "tiempo_mediana_s": g["tiempo_s"].median(), "tiempo_peor_s": g["tiempo_s"].max()}
        ex = exacta[(exacta["orden"] == orden) & (exacta["T_pp"] == T) & (exacta["cumple"] == True)]
        ex = ex.iloc[0] if len(ex) else None
        if len(fact):
            idx = orden_lexicografico(fact, orden)
            mejor, peor = fact.loc[idx[0]], fact.loc[idx[-1]]
            fila["semilla_mejor"], fila["semilla_peor"] = int(mejor["semilla"]), int(peor["semilla"])
        for ind, col in INDICADORES.items():
            if len(fact):
                x = fact[col]
                fila.update({f"{ind}_mejor": mejor[col], f"{ind}_peor": peor[col],
                             f"{ind}_media": x.mean(), f"{ind}_mediana": x.median(),
                             f"{ind}_desv": x.std(ddof=1),
                             f"{ind}_cv": x.std(ddof=1) / abs(x.mean()),
                             f"{ind}_min": x.min(), f"{ind}_max": x.max()})
            if len(fact) and ex is not None:
                z = float(ex[col])
                firmado = (z - fact[col]) / abs(z) * 100
                fila.update({f"{ind}_exacto": z, f"gap_{ind}_abs_medio_pct": firmado.abs().mean(),
                             f"gap_{ind}_abs_mediana_pct": firmado.abs().median(),
                             f"gap_{ind}_abs_max_pct": firmado.abs().max(),
                             f"gap_{ind}_firmado_medio_pct": firmado.mean()})
        filas.append(fila)
    return pd.DataFrame(filas)


def parametros(lam, mult):
    p = [
        ("método", "recocido simulado por etapas (cascada jerárquica, 3 etapas)"),
        ("iteraciones_por_etapa", sa.ITER_POR_ETAPA),
        ("etapas", 3),
        ("evaluaciones_por_cascada (3 × iteraciones + calibración de T0)",
         3 * sa.ITER_POR_ETAPA + 3 * sa.N_ESTADOS_CALIBRACION * sa.N_MOV_POR_ESTADO),
        ("criterio_de_paro", "presupuesto fijo de iteraciones por etapa (sin paro anticipado)"),
        ("movimiento", "cambiar el escenario de un grupo elegido al azar por otro del mismo grupo"),
        ("solucion_inicial", "escenario base de cada grupo (etapa 1); mejor solución de la etapa previa (etapas 2 y 3)"),
        ("enfriamiento", "geométrico de T0 a 1e-3·T0 en las iteraciones de cada etapa"),
        ("razon_T_final", sa.RAZON_T_FINAL),
        ("temperatura_inicial", f"T0 tal que {sa.PROB_ACEPTACION_INICIAL:.0%} de los movimientos aleatorios se acepten (bisección)"),
        ("estados_calibracion_T0", sa.N_ESTADOS_CALIBRACION),
        ("movimientos_por_estado_T0", sa.N_MOV_POR_ESTADO),
        ("lambda_penalizacion", lam),
        ("multiplicador_lambda", mult),
        ("recalculo_de_sumas_cada", sa.RECALCULO_CADA),
        ("tolerancia_de_factibilidad_pp", sa.TOL_FACTIBLE_PP),
        ("theta", THETA),
        ("ordenes_de_prioridad", "R>V>VS y V>R>VS"),
        ("semillas_de_evaluacion", f"{SEMILLAS[0]} a {SEMILLAS[-1]} (30 semillas)"),
        ("semillas_de_calibracion_de_lambda", f"{sa.SEMILLAS_CALIBRACION[0]} a {sa.SEMILLAS_CALIBRACION[-1]}"),
        ("T_valores_pp", ", ".join(str(t) for t in T_VALORES)),
    ]
    return pd.DataFrame(p, columns=["parametro", "valor"])


def main():
    resultados, resumen_csv = leer_csv()
    validar(resultados, resumen_csv)
    ev = Evaluador(construir_escenarios(resultados))
    ctx = sa.Contexto(ev)
    lam, mult = lambda_calibrado()
    print(f"λ = {lam:.6f} (multiplicador {mult})")

    t0 = time.time()
    corridas = correr(ctx, lam)
    corridas.to_csv(RUTA_RESULTADOS / "exp_sa_corridas.csv", index=False)
    exacta = pd.read_csv(RUTA_RESULTADOS / "exp_exacto_cascada.csv")
    res = resumen(corridas, exacta)
    res.to_csv(RUTA_RESULTADOS / "exp_sa_resumen.csv", index=False)
    parametros(lam, mult).to_csv(RUTA_RESULTADOS / "exp_sa_parametros.csv", index=False)
    print(f"Corridas: {len(corridas)}; tiempo total {time.time() - t0:.1f} s")
    print(f"Guardado en: {RUTA_RESULTADOS}")


if __name__ == "__main__":
    main()
