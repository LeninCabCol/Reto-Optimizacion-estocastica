"""
Monte Carlo con 1,000 simulaciones del ruido en el volumen.

Usa el mismo modelo de ruido de `montecarlo.py` (normal multiplicativa en el volumen de cada
producto, correlación ρ dentro de cada grupo territorio–categoría, σ ∈ {5 %, 10 %},
ρ ∈ {0, 0.5, 1}: supuestos del equipo) con N = 1,000 por (solución, configuración), y lo
compara con las corridas de N = 100,000 ya existentes. Las funciones se importan; no se
modifican. Familia de semillas nueva (tipo 3), independiente de las anteriores (0, 1 y 2).

Soluciones evaluadas (48):
  * las 24 de `results/resultados_por_T.csv` (ids 0 a 23; ventana nominal), y
  * las 24 con margen de seguridad de `results/mc_margen_soluciones.csv` (ids 100 a 123).

Probabilidades que se reportan:
  * P_wpi: P(T ≤ WPĨ ≤ T+1)  — probabilidad de satisfacer el WPI (ventana nominal).
  * P_factible_completa: P(WPI en la ventana ∧ R̃ ≥ R_tol ∧ Ṽ ≥ V_tol), con los pisos de la
    cascada exacta de referencia del mismo (orden, T, θ = 10 %) (definición del equipo).
  * P_R_mayor_R0: P(R̃ > R₀).
  * P_R_ge_Rtol y P_V_ge_Vtol: P(R̃ ≥ R_tol) y P(Ṽ ≥ V_tol) por separado; P_factible_completa
    es la intersección de estas dos con la ventana, así que queda acotada por ambas.

Salidas:
  results/exp_mc1000_soluciones.csv          288 filas (48 soluciones × 6 configuraciones).
  results/exp_mc1000_simulaciones_final.csv  valores de cada simulación para las soluciones
                                             finales (T = 3, R>V>VS), en las 6 configuraciones.
  results/exp_mc1000_vs_100k.csv             comparación con N = 100,000.

Ejecución: python src/montecarlo_1000.py   (requiere data/raw/ con los CSV originales)
"""

import time

import numpy as np
import pandas as pd

import montecarlo as mc
from data import RAIZ, construir_escenarios, leer_csv, validar
from evaluate import Evaluador
from muestreo import intervalo_wilson

RUTA_RESULTADOS = RAIZ / "results"
N_SIM = 1000
TIPO_REPORTE = 3          # familia de semillas nueva (0, 1 y 2 ya están en uso)
Z95 = 1.959963984540054
METRICAS = ["R_sobre_R0", "V_sobre_V0", "VS", "VS_mercado_fijo", "WPI_pp"]

def cargar_soluciones():
    """Las 48 soluciones: dataframe con id_solucion, orden, T_pp, metodo, semilla_sa, margen_pp, ids."""
    nominal = pd.read_csv(RUTA_RESULTADOS / "resultados_por_T.csv")
    filas = []
    for i, r in nominal.iterrows():
        metodo = "SA" if str(r["metodo"]).startswith("SA") else "MILP"
        filas.append({"id_solucion": i, "orden": r["orden"], "T_pp": int(r["T_objetivo_pp"]),
                      "metodo": metodo,
                      "semilla_sa": int(r["semilla"]) if metodo == "SA" else None,
                      "margen_pp": 0.0, "escenarios_ids": r["escenarios_ids"]})
    margen = pd.read_csv(RUTA_RESULTADOS / "mc_margen_soluciones.csv")
    for i, g in margen.groupby("id_solucion"):
        r = g.iloc[0]
        filas.append({"id_solucion": int(i), "orden": r["orden"], "T_pp": int(r["T_pp"]),
                      "metodo": r["metodo"],
                      "semilla_sa": None if pd.isna(r["semilla_sa"]) else int(r["semilla_sa"]),
                      "margen_pp": float(r["margen_pp"]), "escenarios_ids": r["escenarios_ids"]})
    return pd.DataFrame(filas)


def pisos(exacta, orden, T):
    """(R_tol, V_tol) de la cascada exacta de referencia del mismo orden y T (θ = 10 %)."""
    fila = exacta[(exacta["orden"] == orden) & (exacta["T_pp"] == T)].iloc[0]
    a, b = orden.split(">")[0], orden.split(">")[1]
    tol = {a: fila["a_tol"], b: fila["b_tol"]}
    return float(tol["R"]), float(tol["V"])


def resumen_metrica(x):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    media, desv = float(x.mean()), float(x.std(ddof=1))
    p5, p50, p95 = np.percentile(x, [5, 50, 95])
    return {"media": media, "ic95_inf": media - Z95 * desv / np.sqrt(n),
            "ic95_sup": media + Z95 * desv / np.sqrt(n), "desv": desv,
            "cv": desv / abs(media), "min": float(x.min()), "max": float(x.max()),
            "p5": float(p5), "p50": float(p50), "p95": float(p95)}


def proporcion(mascara, prefijo):
    k = int(np.sum(mascara))
    lo, hi = intervalo_wilson(k, len(mascara))
    return {prefijo: k / len(mascara), f"{prefijo}_ic95_inf": float(lo),
            f"{prefijo}_ic95_sup": float(hi)}


def main():
    resultados, resumen = leer_csv()
    validar(resultados, resumen)
    esc = construir_escenarios(resultados)
    ev = Evaluador(esc)
    prods = mc.Productos(resultados, esc)
    exacta = pd.read_csv(RUTA_RESULTADOS / "exp_exacto_cascada.csv")
    soluciones = cargar_soluciones()

    # Soluciones finales (T = 3, R>V>VS) cuyos valores por simulación se guardan
    s3 = soluciones[(soluciones["orden"] == "R>V>VS") & (soluciones["T_pp"] == 3)]
    finales = {
        "exacto (MILP), ventana nominal": int(s3[(s3.metodo == "MILP") & (s3.margen_pp == 0) & (s3.id_solucion < 100)].id_solucion.iloc[0]),
        "recocido, ventana nominal": int(s3[(s3.metodo == "SA") & (s3.id_solucion < 100)].id_solucion.iloc[0]),
        "recocido, con margen de seguridad": int(s3[(s3.metodo == "SA") & (s3.id_solucion >= 100)].id_solucion.iloc[0]),
    }
    nombre_final = {v: k for k, v in finales.items()}
    print("Soluciones finales:", finales)

    filas, por_simulacion = [], []
    t0 = time.time()
    for _, s in soluciones.iterrows():
        ids = [int(e) for e in str(s["escenarios_ids"]).split(";")]
        sol = prods.solucion(ids)
        det = ev.evaluar(ev.desde_ids(ids))
        T = int(s["T_pp"])
        R_tol, V_tol = pisos(exacta, s["orden"], T)
        for id_config, (sigma, rho) in enumerate(mc.CONFIGURACIONES):
            sim = mc.simular(sol, sigma, rho, mc.generador(TIPO_REPORTE, int(s["id_solucion"]), id_config),
                             n=N_SIM)
            ventana = (sim["WPI"] >= T) & (sim["WPI"] <= T + 1)
            completa = ventana & (sim["R"] >= R_tol) & (sim["V"] >= V_tol)
            fila = {k: s[k] for k in ["id_solucion", "orden", "T_pp", "metodo", "semilla_sa",
                                      "margen_pp", "escenarios_ids"]}
            fila.update({"sigma_pct": 100 * sigma, "rho": rho, "n_sim": N_SIM,
                         "semilla_ruido": mc.semilla_texto(TIPO_REPORTE, int(s["id_solucion"]), id_config),
                         "det_WPI_pp": float(det["WPI"][0]),
                         "det_R_sobre_R0": float(det["R"][0] / ev.R0),
                         "det_V_sobre_V0": float(det["V"][0] / ev.V0), "det_VS": float(det["VS"][0]),
                         "R_tol_sobre_R0": R_tol / ev.R0, "V_tol_sobre_V0": V_tol / ev.V0})
            valores = {"R_sobre_R0": sim["R"] / ev.R0, "V_sobre_V0": sim["V"] / ev.V0,
                       "VS": sim["VS"], "VS_mercado_fijo": sim["VS_mercado_fijo"],
                       "WPI_pp": sim["WPI"]}
            for m in METRICAS:
                for est, val in resumen_metrica(valores[m]).items():
                    fila[f"{m}_{est}"] = val
            fila.update(proporcion(ventana, "P_wpi"))
            fila.update(proporcion(completa, "P_factible_completa"))
            fila.update(proporcion(sim["R"] > ev.R0, "P_R_mayor_R0"))
            fila["P_bajo_ventana"] = float(np.mean(sim["WPI"] < T))
            fila["P_sobre_ventana"] = float(np.mean(sim["WPI"] > T + 1))
            fila["factor_volumen_min"] = float(sim["factor_min"].min())
            # Descomposición de P_factible_completa: cada piso por separado, sobre las mismas simulaciones
            fila["P_R_ge_Rtol"] = float(np.mean(sim["R"] >= R_tol))
            fila["P_V_ge_Vtol"] = float(np.mean(sim["V"] >= V_tol))
            filas.append(fila)
            if int(s["id_solucion"]) in nombre_final:
                for j in range(N_SIM):
                    por_simulacion.append({
                        "id_solucion": int(s["id_solucion"]), "solucion": nombre_final[int(s["id_solucion"])],
                        "sigma_pct": 100 * sigma, "rho": rho, "simulacion": j + 1,
                        "R_sobre_R0": float(valores["R_sobre_R0"][j]),
                        "V_sobre_V0": float(valores["V_sobre_V0"][j]),
                        "VS": float(valores["VS"][j]), "WPI_pp": float(valores["WPI_pp"][j]),
                        "cumple_wpi": bool(ventana[j]), "cumple_factible_completa": bool(completa[j])})
    tabla = pd.DataFrame(filas)
    tabla.to_csv(RUTA_RESULTADOS / "exp_mc1000_soluciones.csv", index=False)
    pd.DataFrame(por_simulacion).to_csv(RUTA_RESULTADOS / "exp_mc1000_simulaciones_final.csv", index=False)
    print(f"Filas: {len(tabla)}; simulaciones guardadas: {len(por_simulacion)}; "
          f"tiempo {time.time() - t0:.1f} s")

    # ---- Comparación con N = 100,000 ----
    ref = pd.concat([pd.read_csv(RUTA_RESULTADOS / "mc_ruido_soluciones.csv"),
                     pd.read_csv(RUTA_RESULTADOS / "mc_margen_soluciones.csv")])
    union = tabla.merge(ref, on=["id_solucion", "sigma_pct", "rho"], suffixes=("", "_100k"))
    comp = []
    for _, r in union.iterrows():
        for m in ["R_sobre_R0", "V_sobre_V0", "VS", "WPI_pp"]:
            ee = r[f"{m}_desv_100k"] / np.sqrt(N_SIM)
            comp.append({"id_solucion": r["id_solucion"], "sigma_pct": r["sigma_pct"], "rho": r["rho"],
                         "estadistico": f"{m}_media", "valor_1000": r[f"{m}_media"],
                         "valor_100k": r[f"{m}_media_100k"],
                         "diferencia_en_errores_estandar": (r[f"{m}_media"] - r[f"{m}_media_100k"]) / ee})
        p, p100 = r["P_wpi"], r["P_factible"]
        ee = np.sqrt(max(p100 * (1 - p100), 1.0 / N_SIM) / N_SIM)
        comp.append({"id_solucion": r["id_solucion"], "sigma_pct": r["sigma_pct"], "rho": r["rho"],
                     "estadistico": "P_wpi", "valor_1000": p, "valor_100k": p100,
                     "diferencia_en_errores_estandar": (p - p100) / ee})
    comp = pd.DataFrame(comp)
    comp.to_csv(RUTA_RESULTADOS / "exp_mc1000_vs_100k.csv", index=False)
    dentro = (comp["diferencia_en_errores_estandar"].abs() <= 3).mean()
    print(f"Comparación con 100,000: {len(comp)} estadísticos; dentro de 3 errores estándar: {dentro:.3%}")
    print(f"Guardado en: {RUTA_RESULTADOS}")


if __name__ == "__main__":
    main()
