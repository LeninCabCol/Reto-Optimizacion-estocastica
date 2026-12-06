"""
Análisis de factibilidad del WPI: la curva "WPI contra función objetivo" y la frontera de factibilidad.

Qué produce:
  results/exp_curva_exacta.csv        R/R0, V/V0, VS y WPI de la cascada exacta (θ = 10 %) para
                                      T de 0 a 7.2 en pasos de 0.1 y los dos órdenes. Sale de la
                                      rejilla que ya se calculó para la aplicación
                                      (app/datos/exacto_rejilla.csv), después de comprobarla contra
                                      `exp_exacto_cascada.csv`. Se descarta la columna de tiempo de
                                      esa rejilla porque se corrió con 6 procesos en paralelo.
  results/exp_curva_sa.csv            recocido con 30 semillas, orden R>V>VS, en los T de la malla
                                      (0, 0.5, …, 7.0, 7.1, 7.2, 7.5): tasa factible, medias, tiempo.
  results/exp_factibilidad_muestreo.csv  proporción de portafolios uniformes que caen en la ventana
                                      [T, T+1], con T = 0, 0.5, …, 8 y N = 10^7 (misma semilla y
                                      bloques que `muestreo.py`), con su intervalo de Wilson. El
                                      número estimado de combinaciones factibles es la proporción
                                      por el tamaño del espacio de búsqueda.
  results/exp_factibilidad_resumen.csv   resumen por categoría de WPI (bajo, medio, alto, cercano al
                                      límite, infactible).

El recocido de la malla usa las mismas semillas (0 a 29) y la misma configuración que
`sa_registro.py`; los T que ya están en `exp_sa_corridas.csv` se reutilizan.

Ejecución: python src/curva_wpi.py [muestreo_rapido]   (el argumento usa N = 10^6 para probar)
"""

import sys
import time

import numpy as np
import pandas as pd

import sa
from data import RAIZ, construir_escenarios, leer_csv, validar
from evaluate import Evaluador
from muestreo import SEMILLA_MUESTREO, TAMANO_BLOQUE, intervalo_wilson
from sa_registro import THETA, lambda_calibrado

RUTA_RESULTADOS = RAIZ / "results"
RUTA_REJILLA = RAIZ / "app" / "datos" / "exacto_rejilla.csv"
ORDEN = sa.ORDENES[0]
T_MALLA_SA = [0.5 * i for i in range(15)] + [7.1, 7.2, 7.5]      # 0, 0.5, ..., 7.0, 7.1, 7.2, 7.5
T_MUESTREO = [0.5 * i for i in range(17)]                        # 0, 0.5, ..., 8
N_COMPLETO = 10 ** 7

CATEGORIAS = [("bajo", 0), ("bajo", 1), ("medio", 3), ("alto", 5), ("alto", 6),
              ("cercano al límite", 7.0), ("cercano al límite", 7.2),
              ("infactible", 7.5), ("infactible", 8.0)]


def curva_exacta():
    """Toma la rejilla de la aplicación y la comprueba contra el registro propio de la cascada exacta."""
    rejilla = pd.read_csv(RUTA_REJILLA)
    propio = pd.read_csv(RUTA_RESULTADOS / "exp_exacto_cascada.csv")
    propio = propio[propio["cumple"] == True]
    comp = rejilla.assign(T=rejilla["T"].round(1)).merge(
        propio.assign(T=propio["T_pp"].round(1)), on=["orden", "T"], suffixes=("_rej", "_prop"))
    err = max(((comp["R_sobre_R0_rej"] - comp["R_sobre_R0_prop"]).abs() / comp["R_sobre_R0_prop"]).max(),
              ((comp["V_sobre_V0_rej"] - comp["V_sobre_V0_prop"]).abs() / comp["V_sobre_V0_prop"]).max(),
              ((comp["VS_rej"] - comp["VS_prop"]).abs() / comp["VS_prop"]).max())
    mismos = bool((comp["escenarios_ids_rej"] == comp["escenarios_ids_prop"]).all())
    print(f"Rejilla vs registro propio: {len(comp)} cascadas comparables, error relativo máximo "
          f"{err:.2e}, mismos escenarios: {mismos}")
    if err > 1e-9 or not mismos:
        raise RuntimeError("La rejilla de la aplicación no coincide con el registro propio.")
    salida = rejilla[rejilla["estado"] == "ok"].drop(columns=["tiempo_s"]).rename(
        columns={"T": "T_pp", "WPI": "WPI_pp"})
    salida.to_csv(RUTA_RESULTADOS / "exp_curva_exacta.csv", index=False)
    return salida, err, len(comp)


def curva_sa(ctx, lam):
    """Recocido en la malla de T; reutiliza los que ya están corridos en exp_sa_corridas.csv."""
    previas = pd.read_csv(RUTA_RESULTADOS / "exp_sa_corridas.csv")
    previas = previas[previas["orden"] == ">".join(ORDEN)]
    tiene = set(np.round(previas["T_pp"].unique(), 6))
    filas = [previas]
    nuevas = []
    for T in T_MALLA_SA:
        if round(T, 6) in tiene:
            continue
        for s in sa.SEMILLAS_EVALUACION:
            r = sa.cascada_sa(ctx, T, ORDEN, THETA, lam, s)
            r["semilla"] = s
            nuevas.append(r)
        print(f"T={T}: recocido listo", flush=True)
    if nuevas:
        filas.append(pd.DataFrame(nuevas))
    todas = pd.concat(filas, ignore_index=True)
    todas = todas[np.isin(np.round(todas["T_pp"], 6), np.round(T_MALLA_SA, 6))]
    resumen = []
    for T, g in todas.groupby("T_pp"):
        f = g[g["cumple"]]
        resumen.append({"T_pp": T, "corridas": len(g), "tasa_factible": len(f) / len(g),
                        "WPI_medio_pp": f["WPI_pp"].mean(),
                        "R_sobre_R0_media": f["R_sobre_R0"].mean(), "R_sobre_R0_desv": f["R_sobre_R0"].std(ddof=1),
                        "V_sobre_V0_media": f["V_sobre_V0"].mean(), "V_sobre_V0_desv": f["V_sobre_V0"].std(ddof=1),
                        "VS_media": f["VS"].mean(), "VS_desv": f["VS"].std(ddof=1),
                        "d_ventana_media_pp": g["d_ventana_pp"].mean(),
                        "tiempo_medio_s": g["tiempo_s"].mean()})
    out = pd.DataFrame(resumen).sort_values("T_pp")
    out.to_csv(RUTA_RESULTADOS / "exp_curva_sa.csv", index=False)
    return out


def muestreo_ventanas(ev, n, semilla=SEMILLA_MUESTREO, bloque=TAMANO_BLOQUE):
    """
    Cuenta, para cada T de la malla, cuántas soluciones al azar (uniformes) caen en [T, T+1].
    Usa la misma secuencia aleatoria que `muestreo.muestrear` (un escenario uniforme por grupo).
    """
    rng = np.random.default_rng(semilla)
    cuentas = np.zeros(len(T_MUESTREO), dtype=np.int64)
    wpi_max = -np.inf
    pos = 0
    while pos < n:
        m = min(bloque, n - pos)
        X = np.empty((m, ev.G), dtype=np.int64)
        for k in range(ev.G):
            filas = ev.filas_por_grupo[k]
            X[:, k] = filas[rng.integers(0, len(filas), size=m)]
        w = ev.evaluar(X)["WPI"]
        wpi_max = max(wpi_max, float(w.max()))
        for i, T in enumerate(T_MUESTREO):
            cuentas[i] += int(np.sum((w >= T) & (w <= T + 1)))
        pos += m
    return cuentas, wpi_max


def tabla_muestreo(ev, n):
    t0 = time.time()
    cuentas, wpi_max = muestreo_ventanas(ev, n)
    log10_espacio = float(np.sum(np.log10([len(f) for f in ev.filas_por_grupo])))
    filas = []
    for T, k in zip(T_MUESTREO, cuentas):
        lo, hi = intervalo_wilson(int(k), n)
        fila = {"T_pp": T, "muestras": n, "factibles": int(k), "proporcion": k / n,
                "ic95_inf": float(lo), "ic95_sup": float(hi)}
        if k > 0:
            fila["combinaciones_factibles_estimadas"] = float(10 ** (np.log10(k / n) + log10_espacio))
            fila["cota_superior_proporcion_regla_de_tres"] = np.nan
        else:
            fila["combinaciones_factibles_estimadas"] = np.nan          # con 0 aciertos no se puede estimar
            fila["cota_superior_proporcion_regla_de_tres"] = 3.0 / n
        filas.append(fila)
    tabla = pd.DataFrame(filas)
    tabla["log10_espacio_de_busqueda"] = log10_espacio
    tabla["WPI_maximo_en_la_muestra_pp"] = wpi_max
    print(f"Muestreo de {n:,} soluciones: {time.time() - t0:.1f} s; WPI máximo observado {wpi_max:.4f}")
    return tabla


def resumen_categorias(exacta_casc, curva, sa_t, muestreo):
    """Resumen por categoría de WPI."""
    fv = pd.read_csv(RUTA_RESULTADOS / "factibilidad_ventana.csv")
    ga_ruta = RUTA_RESULTADOS / "exp_ga_corridas.csv"
    ga = pd.read_csv(ga_ruta) if ga_ruta.exists() else None
    ex = exacta_casc[exacta_casc["orden"] == ">".join(ORDEN)]
    base_R = float(curva[(curva["orden"] == ">".join(ORDEN)) & (curva["T_pp"].round(1) == 0.0)]
                   ["R_sobre_R0"].iloc[0])
    filas = []
    for cat, T in CATEGORIAS:
        fila = {"categoria": cat, "T_pp": T}
        e = ex[np.isclose(ex["T_pp"], T)]
        d_star = fv[np.isclose(fv["T_pp"], T)]
        fila["factible"] = bool(len(e) and e["cumple"].iloc[0] == True)
        if fila["factible"]:
            fila.update({"R_sobre_R0_exacto": float(e["R_sobre_R0"].iloc[0]),
                         "cambio_R_vs_T0_pp": 100 * (float(e["R_sobre_R0"].iloc[0]) - base_R),
                         "V_sobre_V0_exacto": float(e["V_sobre_V0"].iloc[0]),
                         "VS_exacto": float(e["VS"].iloc[0]),
                         "tiempo_exacto_s": float(e["tiempo_total_s"].iloc[0])})
        else:
            fila["tiempo_exacto_s"] = float(e["tiempo_total_s"].iloc[0]) if len(e) else np.nan
        if len(d_star):
            fila["distancia_minima_a_la_ventana_pp"] = float(d_star["d_star_pp"].iloc[0])
        s = sa_t[np.isclose(sa_t["T_pp"], T)]
        if len(s):
            fila.update({"SA_tasa_factible": float(s["tasa_factible"].iloc[0]),
                         "SA_tiempo_medio_s": float(s["tiempo_medio_s"].iloc[0])})
        if ga is not None:
            g = ga[np.isclose(ga["T_pp"], T)]
            if len(g):
                fila.update({"GA_tasa_factible": float(g["cumple"].mean()),
                             "GA_tiempo_medio_s": float(g["tiempo_s"].mean())})
        m = muestreo[np.isclose(muestreo["T_pp"], T)]
        if len(m):
            fila["proporcion_factible_muestreo_uniforme"] = float(m["proporcion"].iloc[0])
            fila["combinaciones_factibles_estimadas"] = float(m["combinaciones_factibles_estimadas"].iloc[0])
        # Ojo con la diferencia: "sin solución factible" es que el recocido tuvo 0 corridas
        # factibles, y una celda vacía es que el método no se ejecutó en ese T. Las celdas
        # vacías no se rellenan con ceros.
        notas = []
        if len(s) and float(s["tasa_factible"].iloc[0]) == 0.0:
            notas.append(f"recocido: 0 de {int(s['corridas'].iloc[0])} corridas factibles")
        if "GA_tasa_factible" not in fila or "distancia_minima_a_la_ventana_pp" not in fila \
                or "proporcion_factible_muestreo_uniforme" not in fila:
            notas.append("celdas vacías: el método no se ejecutó en este T")
        if notas:
            fila["nota"] = "; ".join(notas)
        filas.append(fila)
    out = pd.DataFrame(filas)
    out.to_csv(RUTA_RESULTADOS / "exp_factibilidad_resumen.csv", index=False)
    return out


def main():
    rapido = len(sys.argv) > 1 and sys.argv[1] == "muestreo_rapido"
    resultados, resumen_csv = leer_csv()
    validar(resultados, resumen_csv)
    ev = Evaluador(construir_escenarios(resultados))
    ctx = sa.Contexto(ev)
    lam, _ = lambda_calibrado()

    curva, err, n_comp = curva_exacta()
    sa_t = curva_sa(ctx, lam)
    n = 10 ** 6 if rapido else N_COMPLETO
    muestreo = tabla_muestreo(ev, n)
    if not rapido:
        muestreo.to_csv(RUTA_RESULTADOS / "exp_factibilidad_muestreo.csv", index=False)
        exacta_casc = pd.read_csv(RUTA_RESULTADOS / "exp_exacto_cascada.csv")
        res = resumen_categorias(exacta_casc, curva, sa_t, muestreo)
        pd.set_option("display.width", 250)
        print(res.to_string(index=False))
    print(f"Guardado en: {RUTA_RESULTADOS}")


if __name__ == "__main__":
    main()
