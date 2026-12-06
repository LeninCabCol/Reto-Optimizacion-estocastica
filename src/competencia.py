"""
"Nivel de competencia" (parámetro que pide la materia).

Así lo interpretamos nosotros (es un supuesto, no lo confirmamos con los profesores): la
competencia es el conflicto entre indicadores, y la "ponderación" es el orden de prioridad
(ordinal, no numérico). Por eso se entrega:

  1. Una tabla de correlación entre R, V y VS en las muestras de Monte Carlo, que muestra
     el conflicto. Trae Pearson y Spearman, también por subconjunto factible.
  2. Una tabla descriptiva de las VTM (no entra al modelo, decisión D3):
       π_{c→c'} = Σ_s |vtm_{c'}(s)| / Σ_{c''} Σ_s |vtm_{c''}(s)|,
     con las sumas sobre los escenarios s de la categoría c (todas las columnas c'). Cada
     fila suma 1: es la parte de la transferencia de volumen que genera la categoría c y
     que va a cada categoría c'.
  3. El conteo de signos de las VTM. El signo es ambiguo: cerca de 99.9 % de las que no
     son cero son negativas.

Resultados: results/competencia_correlacion.csv, results/vtm_pi_categoria.csv,
            results/vtm_signos.csv

Ejecución: python src/competencia.py   (usa las muestras de src/muestreo.py)
"""

import numpy as np
import pandas as pd

from data import RAIZ, construir_escenarios, leer_csv, validar
from evaluate import Evaluador
from muestreo import T_VALORES, muestrear, mascara

RUTA_RESULTADOS = RAIZ / "results"
RUTA_RESUMEN = RAIZ / "data" / "raw" / "Resumen de Escenarios.csv"


def correlaciones(muestra):
    """Correlación entre R/R0, V/V0 y VS, en todas las muestras y, por T, en las factibles."""
    cols = {"R/R0": "R_R0", "V/V0": "V_V0", "VS": "VS"}
    filas = []
    subconjuntos = [("todas", np.ones(len(muestra["WPI"]), dtype=bool))]
    for T in T_VALORES:
        subconjuntos.append((f"factible_T{T}", mascara(muestra, T)))
    for nombre, sel in subconjuntos:
        df = pd.DataFrame({etiqueta: muestra[clave][sel].astype(np.float64)
                           for etiqueta, clave in cols.items()})
        for metodo in ["pearson", "spearman"]:
            c = df.corr(method=metodo)
            filas.append({"subconjunto": nombre, "metodo": metodo,
                          "corr_R_V": c.loc["R/R0", "V/V0"],
                          "corr_R_VS": c.loc["R/R0", "VS"],
                          "corr_V_VS": c.loc["V/V0", "VS"],
                          "n": int(sel.sum())})
    return pd.DataFrame(filas)


def tabla_vtm(resumen):
    """π_{c→c'} (fracción normalizada por fila) y conteo de signos de las VTM."""
    cols_vtm = [c for c in resumen.columns if c.startswith("vtm_")]
    absoluto = resumen.groupby("categoria")[cols_vtm].apply(lambda d: d.abs().sum())
    # Las filas son la categoría de origen c; las columnas, la de destino c' (sin el prefijo vtm_)
    absoluto.columns = [c.replace("vtm_", "") for c in absoluto.columns]
    pi = absoluto.div(absoluto.sum(axis=1), axis=0)

    # Cosas de los datos que conviene confirmar
    propia = [(c, pi.loc[c, c]) for c in pi.index if c in pi.columns]
    vtm_F_cero = bool((resumen["vtm_CAT_F"] == 0).all()) if "vtm_CAT_F" in resumen else None

    valores = resumen[cols_vtm].to_numpy().ravel()
    total = valores.size
    negativas = int((valores < 0).sum())
    positivas = int((valores > 0).sum())
    ceros = int((valores == 0).sum())
    signos = pd.DataFrame([{
        "celdas_vtm": total,
        "negativas_pct_total": 100 * negativas / total,
        "cero_pct_total": 100 * ceros / total,
        "positivas_pct_total": 100 * positivas / total,
        "negativas_pct_no_nulas": 100 * negativas / (negativas + positivas),
        "vtm_CAT_F_siempre_cero": vtm_F_cero,
    }])
    return pi, propia, signos


def main():
    resultados, resumen_csv = leer_csv()
    validar(resultados, resumen_csv)
    esc = construir_escenarios(resultados)
    ev = Evaluador(esc)
    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)

    # 1. Correlaciones en las muestras de Monte Carlo (misma semilla y diseño)
    muestra = muestrear(ev)
    corr = correlaciones(muestra)
    corr.to_csv(RUTA_RESULTADOS / "competencia_correlacion.csv", index=False)
    print("Correlaciones (todas las muestras):")
    print(corr[corr["subconjunto"] == "todas"].to_string(index=False))

    # 2. VTM descriptivas
    resumen = pd.read_csv(RUTA_RESUMEN)
    pi, propia, signos = tabla_vtm(resumen)
    pi.to_csv(RUTA_RESULTADOS / "vtm_pi_categoria.csv")
    signos.to_csv(RUTA_RESULTADOS / "vtm_signos.csv", index=False)
    print("\nπ_{c→c'} (filas: categoría de origen):")
    print(pi.round(4).to_string())
    print("\nSignos de las VTM:")
    print(signos.to_string(index=False))
    print("Fracción sobre la diagonal (debe ser 0, la columna propia vale 0):",
          [(c, round(float(v), 6)) for c, v in propia])
    print(f"\nGuardado en: {RUTA_RESULTADOS}")


if __name__ == "__main__":
    main()
