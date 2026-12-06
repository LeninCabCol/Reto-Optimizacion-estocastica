"""
Comparación modelo exacto (MILP) vs metaheurística (recocido) y soluciones finales por T.

El gap se calcula por indicador, sin un Z escalar (no hay ponderaciones):
    Gap(%) = |Z_exacto − Z_método| / |Z_exacto| × 100,   con Z ∈ {R/R0, V/V0, VS} de la solución final
y también firmado, (Z_exacto − Z_método)/|Z_exacto| × 100, donde un valor positivo quiere decir
que el método queda por debajo del exacto (igual que en el Entregable 2). Un gap firmado negativo
en R o V no significa que el recocido le gane al óptimo: en la cascada, la etapa 3 solo exige un
piso para los dos primeros indicadores, no un valor.

Salidas:
  results/exp_comparacion_exacto_vs_sa.csv   tabla con el formato que pide la materia
        (instancia, método, mejor solución, promedio, WPI, gap, tiempo, % factible):
        I1 por T y orden (con el algoritmo genético de referencia), e I2, I3 y las
        subinstancias con su T de experimento.
  results/exp_soluciones_T0a5.csv   soluciones finales para T = 0 a 5 (PDF del reto, sec. 11.3):
        vector de escenarios, WPI obtenido, Revenue, Volume, Value Share y si cumple. Trae el
        mejor recocido de las 30 semillas (entre las factibles, la de mayor Value Share, con la
        misma regla de resultados_por_T.csv) y la solución exacta; incluye T = 7.5, que no tiene
        solución. Del algoritmo genético se toma la de mayor Revenue, porque solo maximiza eso.

Ejecución: python src/comparacion_final.py
"""

import numpy as np
import pandas as pd

from data import RAIZ

RUTA_RESULTADOS = RAIZ / "results"
IND = {"R": "R_sobre_R0", "V": "V_sobre_V0", "VS": "VS"}


def mejor_recocido(factibles):
    """Mejor corrida factible del recocido: la de mayor Value Share.

    Es la regla que `resultados.py` (tabla_por_T) usa para `resultados_por_T.csv`, así que las
    dos tablas eligen la misma semilla. Vale para cualquier orden de prioridad.
    """
    return factibles.sort_values("VS", ascending=False).iloc[0]


def gaps(ref, x):
    """Gap absoluto y firmado (%) de un valor frente a su referencia exacta."""
    return abs(ref - x) / abs(ref) * 100, (ref - x) / abs(ref) * 100


def tabla_I1(exacta, sa_c, ga_c):
    filas = []
    for orden in ["R>V>VS", "V>R>VS"]:
        for T in sorted(set(exacta["T_pp"]) & set(sa_c["T_pp"])):
            e = exacta[(exacta["orden"] == orden) & np.isclose(exacta["T_pp"], T)].iloc[0]
            s = sa_c[(sa_c["orden"] == orden) & np.isclose(sa_c["T_pp"], T)]
            f = s[s["cumple"]]
            base = {"instancia": "I1", "T_pp": T, "orden": orden}
            if e["cumple"] == True:
                filas.append({**base, "metodo": "Exacto (MILP)", "corridas": 1, "pct_factible": 100.0,
                              **{f"mejor_{k}": e[c] for k, c in IND.items()},
                              "WPI_pp": e["WPI_pp"], "tiempo_s": e["tiempo_total_s"]})
            else:
                filas.append({**base, "metodo": "Exacto (MILP)", "corridas": 1, "pct_factible": 0.0,
                              "aviso": "no hay solución factible", "tiempo_s": e["tiempo_total_s"]})
            fila = {**base, "metodo": "Recocido", "corridas": len(s),
                    "pct_factible": 100 * len(f) / len(s), "tiempo_s": s["tiempo_s"].mean(),
                    "tiempo_mejor_s": s["tiempo_s"].min()}
            if len(f):
                mejor = mejor_recocido(f)
                fila.update({f"mejor_{k}": mejor[c] for k, c in IND.items()})
                fila.update({f"promedio_{k}": f[c].mean() for k, c in IND.items()})
                fila["WPI_pp"] = f["WPI_pp"].mean()
                if e["cumple"] == True:
                    for k, c in IND.items():
                        ab = ((e[c] - f[c]).abs() / abs(e[c]) * 100)
                        fi = ((e[c] - f[c]) / abs(e[c]) * 100)
                        fila.update({f"gap_{k}_abs_medio_pct": ab.mean(), f"gap_{k}_abs_max_pct": ab.max(),
                                     f"gap_{k}_firmado_medio_pct": fi.mean()})
            filas.append(fila)
            if orden == "R>V>VS" and ga_c is not None:
                g = ga_c[np.isclose(ga_c["T_pp"], T)]
                if len(g):
                    gf = g[g["cumple"]]
                    fila = {**base, "orden": "R (sin cascada)", "metodo": "Algoritmo genético (solución base)",
                            "corridas": len(g), "pct_factible": 100 * len(gf) / len(g),
                            "tiempo_s": g["tiempo_s"].mean(), "tiempo_mejor_s": g["tiempo_s"].min()}
                    if len(gf):
                        mejor = gf.sort_values("R_sobre_R0", ascending=False).iloc[0]
                        fila.update({f"mejor_{k}": mejor[c] for k, c in IND.items()})
                        fila.update({f"promedio_{k}": gf[c].mean() for k, c in IND.items()})
                        fila["WPI_pp"] = gf["WPI_pp"].mean()
                        if e["cumple"] == True:
                            for k, c in IND.items():
                                ab = ((e[c] - gf[c]).abs() / abs(e[c]) * 100)
                                fi = ((e[c] - gf[c]) / abs(e[c]) * 100)
                                fila.update({f"gap_{k}_abs_medio_pct": ab.mean(),
                                             f"gap_{k}_abs_max_pct": ab.max(),
                                             f"gap_{k}_firmado_medio_pct": fi.mean()})
                    filas.append(fila)
    return pd.DataFrame(filas)


def tabla_otras(esc_tab):
    """Por cada fila de `exp_escalabilidad.csv` que no sea I1 arma una fila de MILP (cascada completa o
    solo nivel 1, según MILP_modo) y, si tiene corridas del recocido, una de recocido (con su T de experimento)."""
    filas = []
    for _, r in esc_tab.iterrows():
        base = {"instancia": r["instancia"], "T_pp": r["T_pp"], "orden": "R>V>VS",
                "sintetica": r["sintetica"], "escenarios": r["escenarios"]}
        modo = str(r["MILP_modo"])
        if modo.startswith("cascada completa"):
            filas.append({**base, "metodo": "Exacto (MILP)", "corridas": 1, "pct_factible": 100.0,
                          "mejor_R": r["MILP_R_sobre_R0"], "mejor_V": r["MILP_V_sobre_V0"],
                          "mejor_VS": r["MILP_VS"], "WPI_pp": r["MILP_WPI_pp"],
                          "tiempo_s": r["MILP_tiempo_total_s"], "estado": r["MILP_estado"]})
        elif modo.startswith("solo nivel 1"):
            filas.append({**base, "metodo": "Exacto (MILP), solo nivel 1", "corridas": 1,
                          "mejor_R": r["MILP_R_nivel1_sobre_R0"], "tiempo_s": r["MILP_tiempo_total_s"],
                          "estado": r["MILP_estado"], "cota_R": r.get("MILP_cota_R_sobre_R0"),
                          "brecha_reportada": r.get("MILP_brecha_reportada")})
        else:
            raise ValueError(f"modo de MILP no reconocido: {modo}")
        if pd.isna(r["SA_corridas"]):          # fila que solo trae el MILP (cascada completa de I3), sin recocido
            continue
        fila = {**base, "metodo": "Recocido", "corridas": r["SA_corridas"],
                "pct_factible": 100 * r["SA_factibles"] / r["SA_corridas"],
                "mejor_R": r["SA_R_mejor"], "mejor_V": r["SA_V_mejor"], "mejor_VS": r["SA_VS_mejor"],
                "promedio_R": r["SA_R_media"], "promedio_V": r["SA_V_media"], "promedio_VS": r["SA_VS_media"],
                "tiempo_s": r["SA_tiempo_medio_s"], "tiempo_mejor_s": r["SA_tiempo_mejor_s"]}
        for k in ["R", "V", "VS"]:
            col = f"gap_SA_{k}_abs_medio_pct"
            if col in r and not pd.isna(r[col]):
                fila[f"gap_{k}_abs_medio_pct"] = r[col]
        filas.append(fila)
    return pd.DataFrame(filas)


def soluciones_T(exacta, sa_c, R0, V0):
    filas = []
    for orden in ["R>V>VS", "V>R>VS"]:
        for T in [0, 1, 2, 3, 4, 5, 7.5]:
            e = exacta[(exacta["orden"] == orden) & np.isclose(exacta["T_pp"], T)].iloc[0]
            if e["cumple"] == True:
                filas.append({"orden": orden, "WPI_objetivo_pp": T, "metodo": "Exacto (MILP)",
                              "escenarios_ids": e["escenarios_ids"], "WPI_obtenido_pp": e["WPI_pp"],
                              "Revenue": e["R_sobre_R0"] * R0, "Volume": e["V_sobre_V0"] * V0,
                              "Value_Share": e["VS"], "cumple": True})
            else:
                filas.append({"orden": orden, "WPI_objetivo_pp": T, "metodo": "Exacto (MILP)",
                              "cumple": False, "aviso": "no existe solución factible: el WPI objetivo "
                              "supera el máximo alcanzable (7.236251 %)"})
            s = sa_c[(sa_c["orden"] == orden) & np.isclose(sa_c["T_pp"], T)]
            f = s[s["cumple"]]
            if len(f):
                m = mejor_recocido(f)
                filas.append({"orden": orden, "WPI_objetivo_pp": T,
                              "metodo": f"Recocido (mejor de 30; semilla {int(m['semilla'])})",
                              "escenarios_ids": m["escenarios_ids"], "WPI_obtenido_pp": m["WPI_pp"],
                              "Revenue": m["R_sobre_R0"] * R0, "Volume": m["V_sobre_V0"] * V0,
                              "Value_Share": m["VS"], "cumple": True})
            else:
                filas.append({"orden": orden, "WPI_objetivo_pp": T, "metodo": "Recocido (30 semillas)",
                              "cumple": False, "aviso": "ninguna de las 30 corridas encontró solución "
                              "factible; el recocido no devuelve soluciones infactibles"})
    return pd.DataFrame(filas)


def main():
    exacta = pd.read_csv(RUTA_RESULTADOS / "exp_exacto_cascada.csv")
    sa_c = pd.read_csv(RUTA_RESULTADOS / "exp_sa_corridas.csv")
    ga_ruta = RUTA_RESULTADOS / "exp_ga_corridas.csv"
    ga_c = pd.read_csv(ga_ruta) if ga_ruta.exists() else None
    inst = pd.read_csv(RUTA_RESULTADOS / "exp_instancias.csv").set_index("instancia")
    R0, V0 = float(inst.loc["I1", "R0"]), float(inst.loc["I1", "V0"])

    t1 = tabla_I1(exacta, sa_c, ga_c)
    esc_ruta = RUTA_RESULTADOS / "exp_escalabilidad.csv"
    partes = [t1]
    if esc_ruta.exists():
        esc_tab = pd.read_csv(esc_ruta)
        partes.append(tabla_otras(esc_tab[esc_tab["instancia"] != "I1"]))
    tabla = pd.concat(partes, ignore_index=True)
    for col in ["corridas"]:                     # se dejan como enteros aunque haya celdas vacías
        if col in tabla:
            tabla[col] = tabla[col].astype("Int64")
    tabla.to_csv(RUTA_RESULTADOS / "exp_comparacion_exacto_vs_sa.csv", index=False)
    soluciones_T(exacta, sa_c, R0, V0).to_csv(RUTA_RESULTADOS / "exp_soluciones_T0a5.csv", index=False)
    print(f"Comparación: {len(tabla)} filas. Soluciones por T: guardadas.")
    print(f"Guardado en: {RUTA_RESULTADOS}")


if __name__ == "__main__":
    main()
