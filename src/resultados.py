"""
Resultados preliminares (resumen de la cascada exacta, el recocido y el algoritmo genético).

Produce tres tablas en results/:

  1. resultados_por_T.csv
     Para cada orden de prioridad y cada T ∈ {0,…,5} (θ = 10 %): WPI objetivo, vector de
     escenarios (orden canónico de grupos), WPI obtenido, Revenue, Volume, Value Share, si
     cumple y la distancia a la ventana. Se muestra el mejor de las 30 semillas del recocido
     (entre las factibles, la de mayor VS final) y la solución exacta de la cascada.
     Si ninguna semilla es factible, se indica y se reporta la distancia mínima.

  2. comparacion_metodos.csv
     Por método (recocido, algoritmo genético base y MILP), orden y T: tasa de factibilidad,
     gap relativo medio/mínimo/máximo frente al exacto en R, V y VS (solo corridas
     factibles; gap = (exacto − obtenido)/exacto), tiempo y número de evaluaciones.
       * Recocido y MILP: se comparan con la cascada exacta del mismo orden y θ = 10 %.
       * Algoritmo genético (solo maximiza R): se compara con el máximo exacto de R.

  3. sensibilidad_theta.csv
     Recocido para θ ∈ {0, 5, 10, 20} %: tasa de factibilidad y gaps medios frente a la
     cascada exacta con el mismo θ.

Ejecución: python src/resultados.py   (requiere los CSV de la cascada exacta, el recocido y el genético)
"""

import numpy as np
import pandas as pd

from data import RAIZ, construir_escenarios, leer_csv, valores_base, validar
from evaluate import Evaluador  # noqa: F401  (se importa para documentar el flujo)

RUTA_RESULTADOS = RAIZ / "results"
ORDEN_PRINCIPAL = "R>V>VS"
ORDEN_COMPARACION = "V>R>VS"
THETA_BASE = 10.0


def gap(exacto, obtenido):
    """Gap relativo positivo cuando el método queda por debajo del exacto."""
    return (exacto - obtenido) / exacto


def resumen_gap(serie):
    """Medio, mínimo y máximo de una serie de gaps (ignora NaN)."""
    s = pd.Series(serie).dropna()
    if s.empty:
        return np.nan, np.nan, np.nan
    return float(s.mean()), float(s.min()), float(s.max())


def tabla_por_T(sa, exacta, base):
    """Mejor de las 30 semillas por T y orden (θ = 10 %), con la solución exacta al lado."""
    filas = []
    for orden in [ORDEN_PRINCIPAL, ORDEN_COMPARACION]:
        for T in range(6):
            corr = sa[(sa["orden"] == orden) & (sa["theta_pct"] == THETA_BASE) & (sa["T_pp"] == T)]
            factibles = corr[corr["cumple"]]
            if len(factibles):
                mejor = factibles.sort_values("VS", ascending=False).iloc[0]
                metodo = f"SA: mejor de {len(corr)} semillas (semilla {int(mejor['semilla'])})"
                aviso = ""
            else:
                mejor = corr.sort_values("d_ventana_pp").iloc[0]
                metodo = f"SA: ninguna de {len(corr)} semillas es factible"
                aviso = "NO HAY SOLUCIÓN FACTIBLE con el recocido; se reporta la de menor distancia"
            filas.append(_fila(orden, T, metodo, mejor, base, aviso))
            e = exacta[(orden, THETA_BASE, T)]
            filas.append({**_fila(orden, T, "MILP exacto", e, base, ""),
                          "semilla": np.nan,
                          "escenarios_ids": e["escenarios_ids"]})
    return pd.DataFrame(filas)


def _fila(orden, T, metodo, r, base, aviso):
    """Una fila de la tabla por T con valores absolutos y relativos."""
    # Las corridas del recocido llevan 'cumple'; la cascada exacta lleva 'cumple_ventana'
    cumple = r["cumple"] if "cumple" in r else r["cumple_ventana"]
    return {
        "orden": orden, "T_objetivo_pp": T, "metodo": metodo,
        "semilla": r.get("semilla", np.nan),
        "escenarios_ids": r["escenarios_ids"],
        "WPI_obtenido_pp": r["WPI_pp"],
        "Revenue": r["R_sobre_R0"] * base["R0"], "Revenue_sobre_R0": r["R_sobre_R0"],
        "Volume": r["V_sobre_V0"] * base["V0"], "Volume_sobre_V0": r["V_sobre_V0"],
        "Value_Share": r["VS"],
        "cumple": bool(cumple),
        "distancia_pp": r.get("d_ventana_pp", 0.0),
        "aviso": aviso,
    }


def comparacion_metodos(sa, ga, exacta, referencia_R):
    """Tasa de factibilidad y gaps por método, orden y T."""
    filas = []
    for orden in [ORDEN_PRINCIPAL, ORDEN_COMPARACION]:
        for T in range(6):
            # ---- Recocido (θ = 10 %) ----
            corr = sa[(sa["orden"] == orden) & (sa["theta_pct"] == THETA_BASE) & (sa["T_pp"] == T)]
            e = exacta[(orden, THETA_BASE, T)]
            f = corr[corr["cumple"]]
            filas.append(_fila_metodo("recocido por etapas", orden, T, len(corr), f,
                                      e, corr["evaluaciones"].mean(), corr["tiempo_s"].mean()))
            # ---- MILP exacto (referencia) ----
            filas.append({"metodo": "MILP exacto", "orden": orden, "T_pp": T,
                          "corridas": 1, "tasa_factible": 1.0,
                          "gap_R_medio": 0.0, "gap_R_min": 0.0, "gap_R_max": 0.0,
                          "gap_V_medio": 0.0, "gap_V_min": 0.0, "gap_V_max": 0.0,
                          "gap_VS_medio": 0.0, "gap_VS_min": 0.0, "gap_VS_max": 0.0,
                          "evaluaciones_medias": np.nan, "tiempo_medio_s": e["tiempo_s"]})
        # ---- Algoritmo genético base (solo R): comparación contra el máximo exacto de R ----
        if orden == ORDEN_PRINCIPAL:
            for T in range(6):
                g = ga[ga["T_pp"] == T]
                ref = referencia_R.loc[T]
                fg = g[g["cumple"]]
                filas.append(_fila_metodo_ga(T, len(g), fg, ref))
    return pd.DataFrame(filas)


def _fila_metodo(nombre, orden, T, n, factibles, exacto_fila, evals_media, tiempo_medio):
    """Fila de métricas de recocido frente a la cascada exacta del mismo orden y θ."""
    g_R = gap(exacto_fila["R_sobre_R0"], factibles["R_sobre_R0"])
    g_V = gap(exacto_fila["V_sobre_V0"], factibles["V_sobre_V0"])
    g_VS = gap(exacto_fila["VS"], factibles["VS"])
    out = {"metodo": nombre, "orden": orden, "T_pp": T, "corridas": n,
           "tasa_factible": len(factibles) / n if n else np.nan,
           "evaluaciones_medias": evals_media, "tiempo_medio_s": tiempo_medio}
    for nombre_g, serie in [("R", g_R), ("V", g_V), ("VS", g_VS)]:
        m, mn, mx = resumen_gap(serie)
        out[f"gap_{nombre_g}_medio"], out[f"gap_{nombre_g}_min"], out[f"gap_{nombre_g}_max"] = m, mn, mx
    return out


def _fila_metodo_ga(T, n, factibles, ref):
    """Fila del algoritmo genético (solo R): gaps frente al máximo exacto de R."""
    g_R = gap(ref["R_sobre_R0"], factibles["R_sobre_R0"])
    g_V = gap(ref["V_sobre_V0"], factibles["V_sobre_V0"])
    g_VS = gap(ref["VS"], factibles["VS"])
    out = {"metodo": "algoritmo genético base (solo R)", "orden": "R (sin cascada)", "T_pp": T,
           "corridas": n, "tasa_factible": len(factibles) / n if n else np.nan,
           "evaluaciones_medias": factibles["evaluaciones"].mean() if len(factibles) else np.nan,
           "tiempo_medio_s": np.nan}
    for nombre_g, serie in [("R", g_R), ("V", g_V), ("VS", g_VS)]:
        m, mn, mx = resumen_gap(serie)
        out[f"gap_{nombre_g}_medio"], out[f"gap_{nombre_g}_min"], out[f"gap_{nombre_g}_max"] = m, mn, mx
    return out


def sensibilidad_theta(sa, exacta):
    """Recocido para cada θ: tasa de factibilidad y gaps medios frente a la cascada del mismo θ."""
    filas = []
    for orden in [ORDEN_PRINCIPAL, ORDEN_COMPARACION]:
        for theta in sorted(sa["theta_pct"].unique()):
            for T in range(6):
                corr = sa[(sa["orden"] == orden) & (sa["theta_pct"] == theta) & (sa["T_pp"] == T)]
                e = exacta[(orden, float(theta), T)]
                f = corr[corr["cumple"]]
                fila = _fila_metodo("recocido por etapas", orden, T, len(corr), f, e,
                                    corr["evaluaciones"].mean(), corr["tiempo_s"].mean())
                fila["theta_pct"] = theta
                filas.append(fila)
    return pd.DataFrame(filas)


def cargar_exacta():
    c = pd.read_csv(RUTA_RESULTADOS / "cascada_exacta.csv")
    return {(r.orden, float(r.theta_pct), int(r.T_pp)): r._asdict()
            for r in c.itertuples(index=False)}


def main():
    resultados, resumen = leer_csv()
    validar(resultados, resumen)
    esc = construir_escenarios(resultados)
    base = valores_base(esc)

    sa = pd.read_csv(RUTA_RESULTADOS / "sa_corridas.csv")
    ga = pd.read_csv(RUTA_RESULTADOS / "ga_corridas.csv")
    referencia_R = pd.read_csv(RUTA_RESULTADOS / "max_revenue_exacto.csv").set_index("T_pp")
    exacta = cargar_exacta()

    tabla = tabla_por_T(sa, exacta, base)
    tabla.to_csv(RUTA_RESULTADOS / "resultados_por_T.csv", index=False)
    comparacion = comparacion_metodos(sa, ga, exacta, referencia_R)
    comparacion.to_csv(RUTA_RESULTADOS / "comparacion_metodos.csv", index=False)
    sens = sensibilidad_theta(sa, exacta)
    sens.to_csv(RUTA_RESULTADOS / "sensibilidad_theta.csv", index=False)

    pd.set_option("display.width", 220)
    print(tabla[["orden", "T_objetivo_pp", "metodo", "WPI_obtenido_pp", "Revenue_sobre_R0",
                 "Volume_sobre_V0", "Value_Share", "cumple"]].round(5).to_string(index=False))
    print("\nComparación de métodos (θ = 10 %):")
    print(comparacion.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
