"""
Verificación independiente de los máximos de Revenue por T.

Dos comprobaciones:
  1. Una cota superior por relajación de Lagrange de la ventana superior WPI ≤ T+1:
       L(μ) = Σ_g max_s [ R_s − μ·(num_s − (T+1)/100·R_s) ],   μ ≥ 0
     Para cualquier x factible, R(x) ≤ L(μ) con todo μ ≥ 0, así que min_μ L(μ) es una cota
     superior válida del máximo de Revenue. Si queda muy cerca del valor del MILP, el MILP
     queda verificado con un método distinto.
  2. Un diagnóstico del valor de referencia anterior para T = 0: se vuelve a resolver el MILP
     con mip_rel_gap = 1e-4 (el valor por defecto de HiGHS) para ver si reproduce la cifra
     del cálculo anterior (R/R0 = 1.00975, WPI = 0.996).

Ejecución: python src/verificar_exacto.py   (escribe results/verificacion_lagrange.csv)
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

import exacto
from data import RAIZ, construir_escenarios, leer_csv, validar
from evaluate import Evaluador

RUTA_RESULTADOS = RAIZ / "results"


def cota_lagrange(ev, T):
    """Calcula min_μ≥0 L(μ), la cota del máximo de Revenue con el límite superior T+1 (pp)."""
    G = ev.G
    U = T + 1.0

    def L(mu):
        # Puntaje de cada escenario: R − μ·(num − U/100·R). Como se separa por grupo, basta el máximo de cada uno.
        puntaje = ev.R - mu * (ev.num - (U / 100.0) * ev.R)
        return float(sum(puntaje[f].max() for f in ev.filas_por_grupo))

    # μ no tiene unidades (R y num están en MXN). L(μ) es convexa, así que se busca en una
    # malla logarítmica amplia y luego se afina alrededor del mínimo.
    mallas = np.concatenate([[0.0], np.logspace(-8, 4, 600)])
    valores = [L(m) for m in mallas]
    i = int(np.argmin(valores))
    lo = mallas[max(i - 1, 0)]
    hi = mallas[min(i + 1, len(mallas) - 1)]
    res = minimize_scalar(L, bounds=(lo, hi), method="bounded",
                          options={"xatol": 1e-14})
    return min(res.fun, min(valores))


def main():
    resultados, resumen = leer_csv()
    validar(resultados, resumen)
    esc = construir_escenarios(resultados)
    ev = Evaluador(esc)
    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)

    filas = []
    for T in exacto.T_VALORES:
        x, _ = exacto.milp_optimo(ev, T, T + 1, "R")
        r_milp = float(ev.evaluar(x)["R"][0])
        cota = cota_lagrange(ev, T)
        brecha = (cota - r_milp) / r_milp
        filas.append({"T_pp": T, "R_milp": r_milp, "R_sobre_R0_milp": r_milp / ev.R0,
                      "cota_superior_lagrange": cota, "cota_sobre_R0": cota / ev.R0,
                      "brecha_relativa": brecha})
        print(f"T={T}: R/R0 MILP = {r_milp / ev.R0:.6f}  cota Lagrange = {cota / ev.R0:.6f}  "
              f"brecha relativa = {brecha:.2e}")
    tabla = pd.DataFrame(filas)
    tabla.to_csv(RUTA_RESULTADOS / "verificacion_lagrange.csv", index=False)

    # Diagnóstico de la referencia (T = 0) con la brecha por defecto de HiGHS
    gap_original = exacto.MIP_REL_GAP
    try:
        exacto.MIP_REL_GAP = 1e-4
        x0, _ = exacto.milp_optimo(ev, 0, 1, "R")
        v0 = ev.evaluar(x0)
        print(f"\nDiagnóstico T=0 con mip_rel_gap=1e-4: R/R0={v0['R'][0] / ev.R0:.5f} "
              f"V/V0={v0['V'][0] / ev.V0:.5f} WPI={v0['WPI'][0]:.4f} VS={v0['VS'][0]:.5f} "
              f"(referencia previa: 1.00975, 0.99630, 0.996, 0.60249)")
    finally:
        exacto.MIP_REL_GAP = gap_original

    print("\nBrecha máxima Lagrange vs MILP:", f"{tabla['brecha_relativa'].max():.2e}")

    # Escenarios con volumen menor que la base (98.3 % contra 98.6 % de la cifra anterior).
    # Se compara V_s con V0_g, el volumen base del grupo. Estricto: V < V0; no estricto: V ≤ V0.
    n = len(esc)
    V = esc["V"].to_numpy()
    V0g = esc["V0_g"].to_numpy()
    estricto = int((V < V0g).sum())
    no_estricto = int((V <= V0g + 1e-9).sum())
    base_igual = int(((esc["es_base"].to_numpy()) & (np.abs(V - V0g) <= 1e-6)).sum())
    cifras = pd.DataFrame([{
        "escenarios": n,
        "V_menor_estricto": estricto, "pct_estricto": 100 * estricto / n,
        "V_menor_o_igual": no_estricto, "pct_no_estricto": 100 * no_estricto / n,
        "escenarios_base_con_V_igual": base_igual,
    }])
    cifras.to_csv(RUTA_RESULTADOS / "verificacion_volumen_menor_base.csv", index=False)
    print(f"Volumen menor que la base: estricto {100 * estricto / n:.2f} % ({estricto}), "
          f"≤ {100 * no_estricto / n:.2f} % ({no_estricto}); escenarios base con V = V0: {base_igual} "
          f"(referencia previa: 98.3 % y 98.6 %)")


if __name__ == "__main__":
    main()
