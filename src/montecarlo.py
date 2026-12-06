"""
Ruido en el volumen y evaluación de soluciones con Monte Carlo (Entregable 2).

Modelo de ruido para una solución x (un escenario por grupo territorio–categoría):

    ε_i = √ρ · z_g(i) + √(1−ρ) · e_i        z_g, e_i ~ N(0, 1) independientes
    q̃_i = q_i · (1 + σ · ε_i)               (normal con media q_i y desviación σ·q_i, sin truncar)

Entre productos del mismo grupo la correlación es ρ; entre grupos distintos es 0. Los
precios, value_share_* y vtm_* no llevan ruido. Revenue y Volume son lineales en el
volumen, así que con ruido de media cero su valor esperado es el mismo que sin ruido. Lo
que aporta el ruido es dispersión y la probabilidad de cumplir la ventana del WPI. El WPI
y el Value Share son cocientes, y su media sí se aleja un poco de la determinista (se
reporta ese sesgo).

Value Share: la variante principal deja fijo el VS de cada grupo (VS_g); la variante de
sensibilidad deja fijo el mercado estimado RM, que no se mueve con el ruido.

Ejecución: python src/montecarlo.py
Escribe results/mc_ruido_ancla_sigma.csv y results/mc_ruido_soluciones.csv.
"""

import time
from collections import namedtuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from data import RAIZ, LLAVE_GRUPO, construir_escenarios, leer_csv, validar
from evaluate import Evaluador
from muestreo import intervalo_wilson

RUTA_RESULTADOS = RAIZ / "results"

SEMILLA_RUIDO = 20261129
N_SIM = 100_000                 # simulaciones por (solución, configuración)
TAMANO_BLOQUE = 10_000          # simulaciones por bloque; cambiarlo altera la secuencia aleatoria, así que no se toca
SIGMAS = [0.05, 0.10]
RHOS = [0.0, 0.5, 1.0]
CONFIGURACIONES = [(s, r) for s in SIGMAS for r in RHOS]
PERCENTILES = [5, 50, 95]
TIPO_EVALUACION, TIPO_SELECCION, TIPO_VERIFICACION = 0, 1, 2   # familias de semillas independientes entre sí

METRICAS_RESUMEN = ["R_sobre_R0", "V_sobre_V0", "VS", "VS_mercado_fijo", "WPI_pp"]
ESTADISTICOS = ["media", "desv", "p5", "p50", "p95"]
COLUMNAS_BASE = ["id_solucion", "orden", "T_pp", "metodo", "semilla_sa", "margen_pp",
                 "escenarios_ids", "sigma_pct", "rho", "n_sim", "semilla_ruido",
                 "det_WPI_pp", "det_R_sobre_R0", "det_V_sobre_V0", "det_VS"]
COLUMNAS_FINALES = ["P_factible", "ic95_inf", "ic95_sup", "P_bajo_ventana", "P_sobre_ventana",
                    "sd_WPI_analitica_pp", "P_factible_analitica", "factor_volumen_min"]
COLUMNAS_SOLUCIONES = (COLUMNAS_BASE
                       + [f"{m}_{s}" for m in METRICAS_RESUMEN for s in ESTADISTICOS]
                       + COLUMNAS_FINALES)
COLUMNAS_ENTERAS = ["id_solucion", "T_pp", "n_sim", "semilla_sa"]

SolucionProductos = namedtuple(
    "SolucionProductos", "p q delta vs grupo RM_det R_det V_det num_det")


class Productos:
    """
    Filas producto × escenario de Resultados de Optimizacion.csv, con un índice por
    (grupo, escenario) para armar una solución juntando bloques.
    """

    def __init__(self, resultados, esc):
        grupos = esc.drop_duplicates("g")[LLAVE_GRUPO + ["g"]]
        tabla = resultados.merge(grupos, on=LLAVE_GRUPO, how="inner")
        if len(tabla) != len(resultados):
            raise ValueError("Hay filas de Resultados sin grupo en la tabla de escenarios.")
        tabla = tabla.sort_values(["g", "escenario", "id_producto"]).reset_index(drop=True)
        self.indices = tabla.groupby(["g", "escenario"], sort=True).indices
        self.p = tabla["precio_simulado"].to_numpy(dtype=float)
        self.p0 = tabla["precio_base"].to_numpy(dtype=float)
        self.q = tabla["volumen_opt"].to_numpy(dtype=float)
        self.vs = tabla["value_share_opt"].to_numpy(dtype=float)
        self.grupo = tabla["g"].to_numpy(dtype=np.int64)
        self.G = int(esc["g"].max()) + 1

    def solucion(self, ids):
        """
        ids: lista de IDs de escenario, uno por grupo y en el orden de los grupos.
        Devuelve los vectores por producto de la solución y sus totales sin ruido.
        """
        ids = list(ids)
        if len(ids) != self.G:
            raise ValueError(f"La solución debe tener {self.G} escenarios; tiene {len(ids)}.")
        partes = []
        for g, e in enumerate(ids):
            clave = (g, int(e))
            if clave not in self.indices:
                raise ValueError(f"El grupo {g} no tiene el escenario {e}.")
            partes.append(self.indices[clave])
        idx = np.concatenate(partes)
        p, q, vs = self.p[idx], self.q[idx], self.vs[idx]
        delta = p / self.p0[idx] - 1.0
        ingreso = p * q
        return SolucionProductos(
            p=p, q=q, delta=delta, vs=vs, grupo=self.grupo[idx],
            RM_det=float(np.sum(ingreso / vs)),
            R_det=float(np.sum(ingreso)),
            V_det=float(np.sum(q)),
            num_det=float(np.sum(delta * ingreso)))


def generador(tipo, id_solucion, id_config):
    """Generador aleatorio propio de cada (familia, solución, configuración)."""
    return np.random.default_rng(
        np.random.SeedSequence([SEMILLA_RUIDO, tipo, id_solucion, id_config]))


def semilla_texto(tipo, id_solucion, id_config):
    """Texto que identifica la semilla, para anotarlo en los CSV."""
    return f"{SEMILLA_RUIDO}-{tipo}-{id_solucion}-{id_config}"


def generar_epsilon(grupo, rho, m, rng):
    """
    Ruido estándar por producto, en una matriz (m, n_productos). Primero se generan los
    términos de grupo z (m, G) y luego los propios de cada producto e (m, n). Ese orden
    cuenta como parte de la semilla.
    """
    G = int(grupo.max()) + 1
    z = rng.standard_normal((m, G))
    e = rng.standard_normal((m, len(grupo)))
    return np.sqrt(rho) * z[:, grupo] + np.sqrt(1.0 - rho) * e


def indicadores_con_ruido(sol, sigma, eps):
    """Indicadores del portafolio para cada fila de eps (una fila, una simulación)."""
    f = 1.0 + sigma * eps
    qt = sol.q * f
    ing = sol.p * qt
    R = ing.sum(axis=1)
    V = qt.sum(axis=1)
    WPI = 100.0 * (sol.delta * ing).sum(axis=1) / R
    VS = R / (ing / sol.vs).sum(axis=1)
    return {
        "R": R,
        "V": V,
        "WPI": WPI,
        "VS": VS,
        "VS_mercado_fijo": R / sol.RM_det,
        "factor_min": f.min(axis=1),
    }


def simular(sol, sigma, rho, rng, n=N_SIM, bloque=TAMANO_BLOQUE):
    """
    Hace n simulaciones del ruido, por bloques. Devuelve arreglos (n,) de R, V, WPI, VS,
    VS_mercado_fijo y factor_min (el mínimo de 1 + σε en cada simulación), y también
    sigma y rho, que hacen falta para las cifras analíticas.
    """
    claves = ["R", "V", "WPI", "VS", "VS_mercado_fijo", "factor_min"]
    partes = {k: [] for k in claves}
    pos = 0
    while pos < n:
        m = min(bloque, n - pos)
        eps = generar_epsilon(sol.grupo, rho, m, rng)
        ind = indicadores_con_ruido(sol, sigma, eps)
        for k in claves:
            partes[k].append(ind[k])
        pos += m
    out = {k: np.concatenate(v) for k, v in partes.items()}
    out["sigma"] = float(sigma)
    out["rho"] = float(rho)
    return out


def momentos_analiticos(sol, sigma, rho):
    """
    Desviaciones analíticas (para el WPI, aproximación de primer orden):
      Var(R̃) = σ²[(1−ρ) Σ w_i² + ρ Σ_g A_g(w)²],   w_i = p_i q_i
      Var(Ṽ) = σ²[(1−ρ) Σ q_i² + ρ Σ_g A_g(q)²]
      sd(WPĨ) = (100/R)·σ·√((1−ρ) Σ u_i² + ρ Σ_g A_g(u)²),   u_i = (δ_i − num/R)·w_i
    A_g(a) = Σ_{i en g} a_i. Devuelve (sd_R, sd_V, sd_WPI en pp).
    """
    G = int(sol.grupo.max()) + 1

    def por_grupo(a):
        return np.bincount(sol.grupo, weights=a, minlength=G)

    w = sol.p * sol.q
    var_R = sigma ** 2 * ((1.0 - rho) * np.sum(w ** 2) + rho * np.sum(por_grupo(w) ** 2))
    var_V = sigma ** 2 * ((1.0 - rho) * np.sum(sol.q ** 2) + rho * np.sum(por_grupo(sol.q) ** 2))
    u = (sol.delta - sol.num_det / sol.R_det) * w
    var_W = (100.0 / sol.R_det) ** 2 * sigma ** 2 * (
        (1.0 - rho) * np.sum(u ** 2) + rho * np.sum(por_grupo(u) ** 2))
    return float(np.sqrt(var_R)), float(np.sqrt(var_V)), float(np.sqrt(var_W))


def prob_factible_analitica(wpi_det_pp, sd_wpi_pp, T):
    """P(T ≤ WPĨ ≤ T+1) con WPĨ normal de media wpi_det_pp y desviación sd_wpi_pp."""
    return float(norm.cdf((T + 1.0 - wpi_det_pp) / sd_wpi_pp)
                 - norm.cdf((T - wpi_det_pp) / sd_wpi_pp))


def prob_ventana(wpi, T):
    """Fracción de simulaciones dentro de [T, T+1], por debajo de T y por encima de T+1."""
    p_factible = float(np.mean((wpi >= T) & (wpi <= T + 1)))
    p_bajo = float(np.mean(wpi < T))
    p_sobre = float(np.mean(wpi > T + 1))
    return p_factible, p_bajo, p_sobre


def resumir(sim, sol, ev, T):
    """
    Resume una simulación: media, desviación (ddof = 1) y percentiles P5/P50/P95 de R/R0,
    V/V0, VS, VS con mercado fijo y WPI; la probabilidad de caer en la ventana [T, T+1] con
    su intervalo de Wilson, y las cifras analíticas para comparar.
    """
    n = len(sim["R"])
    metricas = {
        "R_sobre_R0": sim["R"] / ev.R0,
        "V_sobre_V0": sim["V"] / ev.V0,
        "VS": sim["VS"],
        "VS_mercado_fijo": sim["VS_mercado_fijo"],
        "WPI_pp": sim["WPI"],
    }
    fila = {}
    for nombre, x in metricas.items():
        x = np.asarray(x, dtype=np.float64)
        p5, p50, p95 = np.percentile(x, PERCENTILES)
        fila[f"{nombre}_media"] = float(x.mean())
        fila[f"{nombre}_desv"] = float(x.std(ddof=1))
        fila[f"{nombre}_p5"] = float(p5)
        fila[f"{nombre}_p50"] = float(p50)
        fila[f"{nombre}_p95"] = float(p95)

    p_factible, p_bajo, p_sobre = prob_ventana(sim["WPI"], T)
    k = int(round(p_factible * n))
    lo, hi = intervalo_wilson(k, n)
    _, _, sd_wpi = momentos_analiticos(sol, sim["sigma"], sim["rho"])
    wpi_det = 100.0 * sol.num_det / sol.R_det
    fila.update({
        "P_factible": p_factible,
        "ic95_inf": float(lo),
        "ic95_sup": float(hi),
        "P_bajo_ventana": p_bajo,
        "P_sobre_ventana": p_sobre,
        "sd_WPI_analitica_pp": sd_wpi,
        "P_factible_analitica": prob_factible_analitica(wpi_det, sd_wpi, T),
        "factor_volumen_min": float(np.min(sim["factor_min"])),
    })
    return fila


def evaluar_solucion(ev, prods, ids, T, meta, tipo, id_solucion):
    """
    Evalúa una solución con las seis configuraciones de ruido y devuelve una lista de
    diccionarios, uno por configuración. meta: orden, metodo, semilla_sa, margen_pp.
    """
    sol = prods.solucion(ids)
    det = ev.evaluar(ev.desde_ids(ids))
    filas = []
    for id_config, (sigma, rho) in enumerate(CONFIGURACIONES):
        sim = simular(sol, sigma, rho, generador(tipo, id_solucion, id_config))
        fila = {
            "id_solucion": id_solucion,
            "orden": meta["orden"],
            "T_pp": T,
            "metodo": meta["metodo"],
            "semilla_sa": meta["semilla_sa"],
            "margen_pp": meta["margen_pp"],
            "escenarios_ids": ";".join(str(int(e)) for e in ids),
            "sigma_pct": 100.0 * sigma,
            "rho": rho,
            "n_sim": len(sim["R"]),
            "semilla_ruido": semilla_texto(tipo, id_solucion, id_config),
            "det_WPI_pp": float(det["WPI"][0]),
            "det_R_sobre_R0": float(det["R"][0] / ev.R0),
            "det_V_sobre_V0": float(det["V"][0] / ev.V0),
            "det_VS": float(det["VS"][0]),
        }
        fila.update(resumir(sim, sol, ev, T))
        filas.append(fila)
    return filas


def tabla_soluciones(filas):
    """Arma el DataFrame con las columnas en orden fijo y los enteros sin decimales."""
    df = pd.DataFrame(filas)[COLUMNAS_SOLUCIONES]
    for c in COLUMNAS_ENTERAS:
        df[c] = df[c].astype("Int64")
    return df


def ancla_sigma(resultados):
    """
    Cambio relativo del volumen en las filas con aumento de precio (precio_simulado/precio_base − 1 > 1e-9).
    Da una idea del orden de magnitud de σ en los datos.
    """
    aumento = resultados[(resultados["precio_simulado"] / resultados["precio_base"] - 1) > 1e-9]
    cambio = aumento["volumen_opt"] / aumento["volumen_base"] - 1
    p25, p50, p75 = np.percentile(cambio, [25, 50, 75])
    return pd.DataFrame([{
        "n_filas": int(len(cambio)),
        "mediana_abs": float(np.median(np.abs(cambio))),
        "p25": float(p25),
        "p50": float(p50),
        "p75": float(p75),
    }])


def main():
    resultados, resumen = leer_csv()
    validar(resultados, resumen)
    esc = construir_escenarios(resultados)
    ev = Evaluador(esc)
    prods = Productos(resultados, esc)
    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)

    ancla = ancla_sigma(resultados)
    ancla.to_csv(RUTA_RESULTADOS / "mc_ruido_ancla_sigma.csv", index=False)
    print("Ancla de σ (cambio relativo del volumen con aumento de precio):")
    print(ancla.to_string(index=False))

    soluciones = pd.read_csv(RUTA_RESULTADOS / "resultados_por_T.csv")
    filas = []
    t0 = time.time()
    for id_solucion in range(len(soluciones)):
        r = soluciones.iloc[id_solucion]
        if not bool(r["cumple"]):
            print(f"Solución {id_solucion} omitida (cumple = False).")
            continue
        ids = [int(e) for e in str(r["escenarios_ids"]).split(";")]
        metodo = "SA" if str(r["metodo"]).startswith("SA") else "MILP"
        meta = {
            "orden": r["orden"],
            "metodo": metodo,
            "semilla_sa": int(r["semilla"]) if metodo == "SA" else None,
            "margen_pp": 0.0,
        }
        T = int(r["T_objetivo_pp"])
        t1 = time.time()
        filas.extend(evaluar_solucion(ev, prods, ids, T, meta, TIPO_EVALUACION, id_solucion))
        print(f"Solución {id_solucion} ({metodo}, {meta['orden']}, T = {T}): "
              f"{time.time() - t1:.1f} s")

    tabla = tabla_soluciones(filas)
    tabla.to_csv(RUTA_RESULTADOS / "mc_ruido_soluciones.csv", index=False)
    print(f"Filas: {len(tabla)}. Tiempo total: {time.time() - t0:.1f} s")
    print(f"Guardado en: {RUTA_RESULTADOS}")


if __name__ == "__main__":
    main()
