"""
Solución final representativa: instancia real I1, WPI objetivo T = 3, orden R>V>VS, θ = 10 %.

La solución principal es la del recocido con margen de seguridad de `results/mc_margen_soluciones.csv`
(id 115: semilla 18, margen 0.10 pp). De referencia está la solución del MILP exacto sin margen
(`results/exp_exacto_cascada.csv`). Las dos van en la misma tabla.

Salidas en el repo (a nivel de grupo territorio–categoría, sin datos por producto):
  results/exp_solucion_final_grupos.csv    Territorio → Categoría → Escenario seleccionado →
        precio base → precio recomendado → ingreso estimado, con la solución del recocido y la
        del MILP. Los precios del grupo son promedios ponderados por volumen:
        precio_base = Σ p⁰·q⁰ / Σ q⁰   y   precio_recomendado = Σ p·q_opt / Σ q_opt.
  results/exp_solucion_final_resumen.csv   indicadores del portafolio de cada solución.
  results/exp_solucion_final_vtm.csv       transferencias de volumen (columnas vtm_*) de los 22
        escenarios elegidos. Es solo descriptivo: no entra al modelo ni a R, V, VS ni WPI.
  results/exp_solucion_final_no_optimizados.csv   por grupo: los productos cuyo precio recomendado
        es igual a precio_base (no optimizados en esa solución) y la diferencia de volumen
        (volumen_opt − volumen_base) de esos productos. Ese volumen no se suma a R.

Salida solo local (es confidencial y no se sube al repo): la carpeta `salidas_locales/` junto
al repo, con el detalle por producto (`solucion_final_productos.csv`).

Ejecución: python src/solucion_final.py   (requiere data/raw/ con los CSV originales)
"""

import numpy as np
import pandas as pd

from data import LLAVE_GRUPO, RAIZ, construir_escenarios, leer_csv, validar
from evaluate import Evaluador

RUTA_RESULTADOS = RAIZ / "results"
RUTA_LOCAL = RAIZ.parent / "salidas_locales"
T = 3
ORDEN = "R>V>VS"
ID_RECOCIDO_MARGEN = 115
TOL_PRECIO = 1e-9


def ids_de(cadena):
    return [int(e) for e in str(cadena).split(";")]


def main():
    resultados, resumen = leer_csv()
    validar(resultados, resumen)
    esc = construir_escenarios(resultados)
    ev = Evaluador(esc)

    margen = pd.read_csv(RUTA_RESULTADOS / "mc_margen_soluciones.csv")
    fila_sa = margen[margen["id_solucion"] == ID_RECOCIDO_MARGEN].iloc[0]
    exacta = pd.read_csv(RUTA_RESULTADOS / "exp_exacto_cascada.csv")
    fila_ex = exacta[(exacta["orden"] == ORDEN) & (exacta["T_pp"] == T)].iloc[0]
    soluciones = {
        "recocido con margen de seguridad": ids_de(fila_sa["escenarios_ids"]),
        "exacto (MILP)": ids_de(fila_ex["escenarios_ids"]),
    }
    if (fila_sa["orden"], int(fila_sa["T_pp"])) != (ORDEN, T):
        raise ValueError("La solución elegida no corresponde a T = 3 y R>V>VS.")

    grupos = esc.drop_duplicates("g")[["g"] + LLAVE_GRUPO].reset_index(drop=True)
    resultados = resultados.merge(grupos, on=LLAVE_GRUPO, how="left")
    resultados["ingreso_base"] = resultados["precio_base"] * resultados["volumen_base"]
    resultados["ingreso_rec"] = resultados["precio_simulado"] * resultados["volumen_opt"]

    filas_grupo, filas_res, filas_no, filas_prod, filas_vtm = [], [], [], [], []
    vtm_cols = [c for c in resumen.columns if c.startswith("vtm_")]
    for nombre, ids in soluciones.items():
        v = ev.evaluar(ev.desde_ids(ids))
        filas_res.append({"solucion": nombre, "T_pp": T, "orden": ORDEN, "theta_pct": 10,
                          "WPI_pp": float(v["WPI"][0]), "R_sobre_R0": float(v["R"][0] / ev.R0),
                          "V_sobre_V0": float(v["V"][0] / ev.V0), "VS": float(v["VS"][0]),
                          "R_base": ev.R0, "V_base": ev.V0, "cumple_ventana": bool(T <= v["WPI"][0] <= T + 1),
                          "escenarios_ids": ";".join(map(str, ids))})
        for g, e in enumerate(ids):
            sub = resultados[(resultados["g"] == g) & (resultados["escenario"] == e)]
            sin_cambio = (sub["precio_simulado"] - sub["precio_base"]).abs() <= TOL_PRECIO * sub["precio_base"]
            g_info = grupos.iloc[g]
            p_base = float((sub["precio_base"] * sub["volumen_base"]).sum() / sub["volumen_base"].sum())
            p_rec = float(sub["ingreso_rec"].sum() / sub["volumen_opt"].sum())
            fila = {"solucion": nombre, "g": g, "territorio": g_info["territorio"],
                    "categoria": g_info["categoria"], "escenario": e,
                    "n_productos": len(sub), "n_productos_con_cambio_de_precio": int((~sin_cambio).sum()),
                    "precio_base_ponderado": p_base, "precio_recomendado_ponderado": p_rec,
                    "cambio_precio_pct": 100 * (p_rec / p_base - 1),
                    "ingreso_base": float(sub["ingreso_base"].sum()),
                    "ingreso_estimado": float(sub["ingreso_rec"].sum()),
                    "volumen_base": float(sub["volumen_base"].sum()),
                    "volumen_estimado": float(sub["volumen_opt"].sum()),
                    "value_share_estimado": float(sub["value_share_opt"].iloc[0])}
            fila["cambio_ingreso_pct"] = 100 * (fila["ingreso_estimado"] / fila["ingreso_base"] - 1)
            filas_grupo.append(fila)
            sn = sub[sin_cambio]
            filas_no.append({"solucion": nombre, "g": g, "territorio": g_info["territorio"],
                             "categoria": g_info["categoria"], "escenario": e,
                             "n_productos": len(sub), "n_no_optimizados": int(sin_cambio.sum()),
                             "dif_volumen_no_optimizados": float((sn["volumen_opt"] - sn["volumen_base"]).sum()),
                             "volumen_base_no_optimizados": float(sn["volumen_base"].sum())})
            for _, r in sub.iterrows():
                filas_prod.append({"solucion": nombre, "territorio": r["territorio"], "categoria": r["categoria"],
                                   "escenario": e, "id_producto": r["id_producto"],
                                   "precio_base": r["precio_base"], "precio_recomendado": r["precio_simulado"],
                                   "volumen_base": r["volumen_base"], "volumen_opt": r["volumen_opt"],
                                   "dif_volumen": r["volumen_opt"] - r["volumen_base"],
                                   "no_optimizado": bool(abs(r["precio_simulado"] - r["precio_base"])
                                                         <= TOL_PRECIO * r["precio_base"])})
            vt = resumen[(resumen["territorio"] == g_info["territorio"]) & (resumen["categoria"] == g_info["categoria"])
                         & (resumen["escenario"] == e)]
            if len(vt) != 1:
                raise ValueError(f"No se encontró una fila única de VTM para el grupo {g}, escenario {e}")
            filas_vtm.append({"solucion": nombre, "territorio": g_info["territorio"],
                              "categoria": g_info["categoria"], "escenario": e,
                              **{c: float(vt[c].iloc[0]) for c in vtm_cols}})

    pd.DataFrame(filas_res).to_csv(RUTA_RESULTADOS / "exp_solucion_final_resumen.csv", index=False)
    grupos_df = pd.DataFrame(filas_grupo)
    grupos_df.to_csv(RUTA_RESULTADOS / "exp_solucion_final_grupos.csv", index=False)
    vtm = pd.DataFrame(filas_vtm)
    totales = vtm.groupby("solucion")[vtm_cols].sum().reset_index()
    totales.insert(1, "territorio", "TOTAL")
    pd.concat([vtm, totales], ignore_index=True).to_csv(RUTA_RESULTADOS / "exp_solucion_final_vtm.csv", index=False)
    no = pd.DataFrame(filas_no)
    no.to_csv(RUTA_RESULTADOS / "exp_solucion_final_no_optimizados.csv", index=False)

    RUTA_LOCAL.mkdir(exist_ok=True)
    pd.DataFrame(filas_prod).to_csv(RUTA_LOCAL / "solucion_final_productos.csv", index=False)
    resumen_no = no.groupby("solucion")[["n_productos", "n_no_optimizados", "dif_volumen_no_optimizados"]].sum()
    print(resumen_no.to_string())
    print(f"Detalle por producto (solo local): {RUTA_LOCAL / 'solucion_final_productos.csv'}")
    print(f"Guardado en: {RUTA_RESULTADOS}")


if __name__ == "__main__":
    main()
