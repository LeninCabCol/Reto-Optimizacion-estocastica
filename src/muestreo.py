"""
Distribución de soluciones factibles e infactibles (Monte Carlo).

Cómo se hace:
  * Se muestrea un escenario por grupo, de forma uniforme e independiente (todos los
    escenarios de un grupo son igual de probables). Es una decisión nuestra: los datos no
    traen probabilidades de elección.
  * N = 10^7 soluciones, en bloques y con semilla fija (SEMILLA_MUESTREO).
  * Para cada WPI objetivo T en {0,…,5}: proporción factible con intervalo de Wilson al
    95 %, histograma del WPI, y media, desviación y percentiles de R/R0, V/V0 y VS, tanto
    en todas las muestras como solo en las factibles.
  * Comparación con el óptimo exacto (el máximo de Revenue por T).

Resultados (carpeta results/ y docs/figuras/):
  montecarlo_factibilidad.csv, montecarlo_resumen.csv,
  montecarlo_histograma_wpi.csv, docs/figuras/montecarlo_histograma_wpi.png

Ejecución: python src/muestreo.py
"""

import numpy as np
import pandas as pd

from data import RAIZ, construir_escenarios, leer_csv, validar
from evaluate import Evaluador

RUTA_RESULTADOS = RAIZ / "results"
RUTA_FIGURAS = RAIZ / "docs" / "figuras"

SEMILLA_MUESTREO = 20261127          # semilla fija (la fecha en que se hizo, 2026-11-27)
N_MUESTRAS = 10 ** 7                 # N = 10^7
TAMANO_BLOQUE = 250_000              # muestras que se procesan a la vez, para no llenar la memoria
T_VALORES = [0, 1, 2, 3, 4, 5]
Z95 = 1.959963984540054              # cuantil normal 97.5 % (IC de Wilson al 95 %)

# Proporción factible de un cálculo anterior con 200,000 muestras, para comparar
REFERENCIA_200K = {0: 0.0001, 1: 0.174, 2: 0.688, 3: 0.134, 4: 0.0037, 5: 0.00001}

PERCENTILES = [1, 5, 25, 50, 75, 95, 99]


def intervalo_wilson(k, n, z=Z95):
    """Intervalo de Wilson al 95 % para una proporción k/n."""
    p = k / n
    denom = 1.0 + z * z / n
    centro = (p + z * z / (2 * n)) / denom
    mitad = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centro - mitad, centro + mitad


def muestrear(ev, n=N_MUESTRAS, semilla=SEMILLA_MUESTREO, bloque=TAMANO_BLOQUE):
    """
    Genera n soluciones al azar (un escenario uniforme por grupo) y evalúa cada una.
    Devuelve un diccionario de arreglos (float32) con WPI, R/R0, V/V0 y VS, y un arreglo
    `pertenencia` (uint8) donde el bit k indica que la muestra cae en la ventana [k, k+1].
    """
    rng = np.random.default_rng(semilla)
    wpi = np.empty(n, dtype=np.float32)
    rr = np.empty(n, dtype=np.float32)
    vr = np.empty(n, dtype=np.float32)
    vs = np.empty(n, dtype=np.float32)
    pertenencia = np.zeros(n, dtype=np.uint8)

    pos = 0
    while pos < n:
        m = min(bloque, n - pos)
        X = np.empty((m, ev.G), dtype=np.int64)
        for k in range(ev.G):
            filas = ev.filas_por_grupo[k]
            X[:, k] = filas[rng.integers(0, len(filas), size=m)]   # uniforme por grupo
        v = ev.evaluar(X)
        w = v["WPI"]
        wpi[pos:pos + m] = w
        rr[pos:pos + m] = v["R"] / ev.R0
        vr[pos:pos + m] = v["V"] / ev.V0
        vs[pos:pos + m] = v["VS"]
        for k in T_VALORES:
            en_ventana = (w >= k) & (w <= k + 1)           # se compara en float64
            pertenencia[pos:pos + m] |= (en_ventana.astype(np.uint8) << k)
        pos += m
    return {"WPI": wpi, "R_R0": rr, "V_V0": vr, "VS": vs, "pertenencia": pertenencia}


def resumen(valores):
    """n, media, desviación y percentiles de un arreglo, calculados en float64."""
    x = np.asarray(valores, dtype=np.float64)
    pct = np.percentile(x, PERCENTILES) if len(x) else [np.nan] * len(PERCENTILES)
    fila = {"n": len(x),
            "media": float(x.mean()) if len(x) else np.nan,
            "desviacion": float(x.std(ddof=1)) if len(x) > 1 else np.nan}
    for p, v in zip(PERCENTILES, pct):
        fila[f"p{p}"] = float(v)
    return fila


def mascara(muestra, T):
    """Máscara de las muestras cuyo WPI cae en la ventana [T, T+1]."""
    return (muestra["pertenencia"] >> T) & 1 == 1


def tabla_resumen(muestra):
    """Estadísticos de R/R0, V/V0, VS y WPI en todas las muestras y, por cada T, en las factibles y las infactibles."""
    metricas = {"R_R0": "R/R0", "V_V0": "V/V0", "VS": "VS", "WPI": "WPI_pp"}
    subconjuntos = [("todas", np.ones(len(muestra["WPI"]), dtype=bool))]
    for T in T_VALORES:
        # Factibles: WPI dentro de [T, T+1]. Infactibles: todo lo demás
        subconjuntos.append((f"factible_T{T}", mascara(muestra, T)))
        subconjuntos.append((f"infactible_T{T}", ~mascara(muestra, T)))

    filas = []
    for nombre, sel in subconjuntos:
        for clave, etiqueta in metricas.items():
            fila = {"subconjunto": nombre, "metrica": etiqueta}
            fila.update(resumen(muestra[clave][sel]))
            filas.append(fila)
    return pd.DataFrame(filas)


def histograma_wpi(muestra, ancho=0.1, maximo=8.0):
    """Cuenta cuántas muestras caen en cada intervalo de `ancho` pp, de 0 a `maximo`."""
    bordes = np.arange(0.0, maximo + ancho / 2, ancho)
    conteos, _ = np.histogram(muestra["WPI"].astype(np.float64), bins=bordes)
    total = len(muestra["WPI"])
    return pd.DataFrame({"inicio_pp": bordes[:-1], "fin_pp": bordes[1:],
                         "conteo": conteos, "fraccion": conteos / total})


def graficar_histograma(hist, ruta):
    """Dibuja el histograma del WPI (matplotlib sin ventana, solo guarda la imagen)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(hist["inicio_pp"], hist["fraccion"], width=0.1, align="edge",
           color="#4C72B0", edgecolor="none")
    for T in T_VALORES:
        ax.axvspan(T, T + 1, alpha=0.06, color="grey")
    ax.set_xlabel("WPI de la solución (pp)")
    ax.set_ylabel("Fracción de las 10⁷ muestras")
    ax.set_title("Distribución del WPI en soluciones aleatorias (uniforme por grupo)")
    ax.set_yscale("log")
    fig.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def main():
    resultados, resumen_csv = leer_csv()
    validar(resultados, resumen_csv)
    esc = construir_escenarios(resultados)
    ev = Evaluador(esc)
    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)

    muestra = muestrear(ev)
    n = len(muestra["WPI"])
    print(f"Muestras: {n:,} (semilla {SEMILLA_MUESTREO}, bloques de {TAMANO_BLOQUE:,})")

    # Máximo de Revenue exacto por T, para comparar
    ref_R = pd.read_csv(RUTA_RESULTADOS / "max_revenue_exacto.csv")
    ref_R = ref_R.set_index("T_pp")["R_sobre_R0"]

    # Proporción factible con su intervalo de Wilson
    filas = []
    for T in T_VALORES:
        sel = mascara(muestra, T)
        k = int(sel.sum())
        lo, hi = intervalo_wilson(k, n)
        R_factibles = muestra["R_R0"][sel]
        filas.append({
            "T_pp": T,
            "factibles": k,
            "proporcion": k / n,
            "ic95_inf": lo,
            "ic95_sup": hi,
            "referencia_200k": REFERENCIA_200K[T],
            "max_R_R0_muestra_factible": float(R_factibles.max()) if k else np.nan,
            "R_R0_optimo_exacto": float(ref_R[T]),
            "muestras_factibles_con_R_mayor_al_optimo": int((R_factibles > ref_R[T] + 1e-9).sum()),
        })
        print(f"T={T}: factibles {k:,} ({k / n:.6f}), IC95 [{lo:.6f}, {hi:.6f}], "
              f"referencia(200k)={REFERENCIA_200K[T]}, "
              f"máx. R/R0 factible={filas[-1]['max_R_R0_muestra_factible']:.5f} "
              f"vs óptimo {ref_R[T]:.5f}")
    pd.DataFrame(filas).to_csv(RUTA_RESULTADOS / "montecarlo_factibilidad.csv", index=False)

    # Estadísticos e histograma
    tabla_resumen(muestra).to_csv(RUTA_RESULTADOS / "montecarlo_resumen.csv", index=False)
    hist = histograma_wpi(muestra)
    hist.to_csv(RUTA_RESULTADOS / "montecarlo_histograma_wpi.csv", index=False)
    graficar_histograma(hist, RUTA_FIGURAS / "montecarlo_histograma_wpi.png")
    print(f"Muestras con WPI > 8 pp (fuera del histograma): {int((muestra['WPI'] > 8).sum())}")
    print(f"WPI mínimo y máximo de la muestra: {muestra['WPI'].min():.5f}, {muestra['WPI'].max():.5f}")


if __name__ == "__main__":
    main()
