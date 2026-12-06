"""
Margen de seguridad en la ventana del WPI (Entregable 2).

Con ruido en el volumen, una solución que queda en el borde de la ventana [T, T+1]
cumple el WPI más o menos la mitad de las veces. Por eso la cascada (MILP y recocido) se
vuelve a correr con la ventana estrechada [T+m, T+1−m]. Para cada orden de prioridad y
cada T se toma el margen m más chico de la rejilla con el que la probabilidad mínima de
cumplir la ventana nominal (sobre las tres correlaciones, con σ = 10 %) llega a 0.95. Las
semillas de selección son otras que las de reporte.

La regla es la misma para MILP y recocido: el margen más chico con P_min ≥ 0.95. Si
ninguno lo logra, se toma el mayor margen evaluado y se marca sin_margen_suficiente.

Ejecución: python src/margen_seguridad.py   (tarda alrededor de una hora)
Escribe results/mc_margen_seleccion.csv, results/mc_margen_soluciones.csv y dos figuras
en docs/figuras/.
"""

import time

import numpy as np
import pandas as pd

import exacto
import montecarlo as mc
import sa
from data import RAIZ, construir_escenarios, leer_csv, validar
from evaluate import Evaluador

RUTA_RESULTADOS = RAIZ / "results"
RUTA_FIGURAS = RAIZ / "docs" / "figuras"

MARGENES = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]   # pp, igual en ambos extremos: ventana [T+m, T+1−m]
OBJETIVO_P = 0.95                                  # probabilidad mínima que se pide
SIGMA_DISENO = 0.10                                # el ruido más alto de la rejilla
THETA = 0.10
T_VALORES = [0, 1, 2, 3, 4, 5]
NOMBRES_ORDEN = ["R>V>VS", "V>R>VS"]
ORDENES = {"R>V>VS": sa.ORDENES[0], "V>R>VS": sa.ORDENES[1]}
METODOS = ["MILP", "SA"]

COLUMNAS_SELECCION = [
    "metodo", "orden", "T_pp", "margen_pp", "semilla_sa", "n_semillas_cumplen", "WPI_pp",
    "R_sobre_R0", "V_sobre_V0", "VS", "costo_R_sobre_R0", "P_rho0", "P_rho05", "P_rho1",
    "P_min", "cumple_objetivo", "elegido", "sin_margen_suficiente", "escenarios_ids", "tiempo_s"]
COLUMNAS_ENTERAS = ["T_pp", "semilla_sa", "n_semillas_cumplen"]


def cargar_lambda():
    """λ del recocido: el de mejor tasa factible y menor error de VS, igual que en la prueba de escala."""
    tabla = pd.read_csv(RUTA_RESULTADOS / "sa_calibracion_lambda.csv")
    elegido = tabla.sort_values(["tasa_factible", "error_abs_VS_medio"],
                                ascending=[False, True]).iloc[0]
    return float(elegido["lam"])


def id_seleccion(idx_metodo, idx_orden, T, idx_margen):
    """Identificador de la familia de selección (semillas que no se repiten con las de reporte)."""
    return ((idx_metodo * 2 + idx_orden) * 6 + T) * len(MARGENES) + idx_margen


def id_robusta(idx_metodo, idx_orden, T):
    """Identificador de las soluciones que se eligieron con margen (semillas de reporte)."""
    return 100 + idx_metodo * 12 + idx_orden * 6 + T


def cascada_con_margen(ev, T, orden, theta, margen):
    """
    Cascada exacta (MILP) con la ventana estrechada [T + margen, T + 1 − margen].
    Sigue la misma lógica que exacto.cascada y exacto.maximizar_vs; con margen 0 da los mismos vectores.
    """
    a, b, _ = orden
    base = {"R": ev.R0, "V": ev.V0}
    L = T + margen
    U = T + 1.0 - margen
    etiqueta = f"orden {'>'.join(orden)}, T = {T}, margen = {margen}"

    def resolver(objetivo, minimos=None):
        x, _ = exacto.milp_optimo(ev, L, U, objetivo, minimos)
        if x is None:
            raise RuntimeError(f"El MILP no tiene solución ({etiqueta}).")
        return x

    # Nivel 1
    x1 = resolver(a)
    a_tol = exacto.umbral(exacto.valor(ev, x1, a), base[a], theta)
    # Nivel 2
    x2 = resolver(b, {a: a_tol - exacto.HOLGURA_REL * base[a]})
    b_tol = exacto.umbral(exacto.valor(ev, x2, b), base[b], theta)
    # Nivel 3: VS con Dinkelbach
    minimos3 = {a: a_tol - exacto.HOLGURA_REL * base[a], b: b_tol - exacto.HOLGURA_REL * base[b]}
    x, lam = x2, exacto.valor(ev, x2, "VS")
    for _ in range(exacto.ITER_MAX_DINKELBACH):
        x_n = resolver(("VS", lam), minimos3)
        vs_n = exacto.valor(ev, x_n, "VS")
        if vs_n <= lam * (1.0 + 1e-12):
            return x
        x, lam = x_n, vs_n
    raise RuntimeError(f"El Dinkelbach de VS no convergió ({etiqueta}).")


def p_diseno(prods, ev, ids, T, id_sol):
    """
    Probabilidad de cumplir la ventana nominal [T, T+1] con σ = 10 % y las tres ρ, usando
    semillas de selección. Devuelve (lista de las tres probabilidades, el mínimo).
    """
    sol = prods.solucion(ids)
    lista = []
    for rho in mc.RHOS:
        id_config = mc.CONFIGURACIONES.index((SIGMA_DISENO, rho))
        sim = mc.simular(sol, SIGMA_DISENO, rho,
                         mc.generador(mc.TIPO_SELECCION, id_sol, id_config))
        p, _, _ = mc.prob_ventana(sim["WPI"], T)
        lista.append(p)
    return lista, min(lista)


def aplicar_eleccion(df):
    """
    Calcula el costo en Revenue frente al margen 0 y elige el margen, por (método, orden, T).
    Se elige el margen más chico con P_min ≥ OBJETIVO_P; si ninguno sirve, el mayor margen
    evaluado, con sin_margen_suficiente = True.
    """
    df = df.copy()
    df["costo_R_sobre_R0"] = np.nan
    df["elegido"] = False
    df["sin_margen_suficiente"] = False
    for _, g in df.groupby(["metodo", "orden", "T_pp"], sort=False):
        margen0 = g[g["margen_pp"] == 0.0]
        if len(margen0):
            df.loc[g.index, "costo_R_sobre_R0"] = g["R_sobre_R0"] - margen0["R_sobre_R0"].iloc[0]
        cumplen = g[g["P_min"] >= OBJETIVO_P]
        if len(cumplen):
            df.loc[cumplen["margen_pp"].idxmin(), "elegido"] = True
        else:
            fin = g["margen_pp"].idxmax()
            df.loc[fin, "elegido"] = True
            df.loc[fin, "sin_margen_suficiente"] = True
    return df


def seleccionar_margen_milp(ev, prods):
    """Prueba todos los márgenes con la cascada exacta (2 órdenes × 6 T × 6 márgenes)."""
    filas = []
    for idx_orden, orden_txt in enumerate(NOMBRES_ORDEN):
        orden = ORDENES[orden_txt]
        for T in T_VALORES:
            for idx_margen, m in enumerate(MARGENES):
                t0 = time.time()
                x = cascada_con_margen(ev, T, orden, THETA, m)
                tiempo = time.time() - t0
                v = ev.evaluar(x)
                ids = ev.a_ids(x)
                lista, pmin = p_diseno(prods, ev, ids, T, id_seleccion(0, idx_orden, T, idx_margen))
                filas.append({
                    "metodo": "MILP", "orden": orden_txt, "T_pp": T, "margen_pp": m,
                    "semilla_sa": None, "n_semillas_cumplen": None,
                    "WPI_pp": float(v["WPI"][0]), "R_sobre_R0": float(v["R"][0] / ev.R0),
                    "V_sobre_V0": float(v["V"][0] / ev.V0), "VS": float(v["VS"][0]),
                    "P_rho0": lista[0], "P_rho05": lista[1], "P_rho1": lista[2],
                    "P_min": pmin, "cumple_objetivo": bool(pmin >= OBJETIVO_P),
                    "escenarios_ids": ";".join(str(int(e)) for e in ids),
                    "tiempo_s": round(tiempo, 3),
                })
        print(f"  MILP orden {orden_txt}: {len(T_VALORES) * len(MARGENES)} cascadas listas")
    return aplicar_eleccion(pd.DataFrame(filas))


def mejor_sa_con_margen(ctx, ev, T, orden_nombre, margen, lam):
    """
    Recocido con la ventana estrechada y las 30 semillas de evaluación. Se queda con las
    corridas factibles tanto para la ventana nominal como para la estrechada y devuelve la
    de mayor VS (si empatan, la de menor semilla). Devuelve None si ninguna cumple.
    """
    corridas = []
    ctx.margen = margen
    try:
        for semilla in sa.SEMILLAS_EVALUACION:
            r = sa.cascada_sa(ctx, T, ORDENES[orden_nombre], THETA, lam, semilla)
            r["semilla"] = semilla
            corridas.append(r)
    finally:
        ctx.margen = 0.0
    validas = [r for r in corridas
               if r["cumple"] and T + margen - 1e-9 <= r["WPI_pp"] <= T + 1 - margen + 1e-9]
    if not validas:
        return None
    mejor = max(validas, key=lambda r: (r["VS"], -r["semilla"]))
    return {**mejor, "n_semillas_cumplen": len(validas)}


def seleccionar_margen_sa(ctx, ev, prods, lam):
    """Prueba los márgenes de menor a mayor con el recocido y para en el primero con P_min ≥ OBJETIVO_P."""
    filas = []
    for idx_orden, orden_txt in enumerate(NOMBRES_ORDEN):
        for T in T_VALORES:
            algun_valor = False
            for idx_margen, m in enumerate(MARGENES):
                t0 = time.time()
                mejor = mejor_sa_con_margen(ctx, ev, T, orden_txt, m, lam)
                tiempo = time.time() - t0
                if mejor is None:
                    filas.append({
                        "metodo": "SA", "orden": orden_txt, "T_pp": T, "margen_pp": m,
                        "semilla_sa": None, "n_semillas_cumplen": None, "WPI_pp": np.nan,
                        "R_sobre_R0": np.nan, "V_sobre_V0": np.nan, "VS": np.nan,
                        "P_rho0": np.nan, "P_rho05": np.nan, "P_rho1": np.nan, "P_min": np.nan,
                        "cumple_objetivo": False, "escenarios_ids": "",
                        "tiempo_s": round(tiempo, 3),
                    })
                    continue
                algun_valor = True
                ids = [int(e) for e in mejor["escenarios_ids"].split(";")]
                lista, pmin = p_diseno(prods, ev, ids, T, id_seleccion(1, idx_orden, T, idx_margen))
                filas.append({
                    "metodo": "SA", "orden": orden_txt, "T_pp": T, "margen_pp": m,
                    "semilla_sa": mejor["semilla"], "n_semillas_cumplen": mejor["n_semillas_cumplen"],
                    "WPI_pp": mejor["WPI_pp"], "R_sobre_R0": mejor["R_sobre_R0"],
                    "V_sobre_V0": mejor["V_sobre_V0"], "VS": mejor["VS"],
                    "P_rho0": lista[0], "P_rho05": lista[1], "P_rho1": lista[2],
                    "P_min": pmin, "cumple_objetivo": bool(pmin >= OBJETIVO_P),
                    "escenarios_ids": mejor["escenarios_ids"], "tiempo_s": round(tiempo, 3),
                })
                if pmin >= OBJETIVO_P:
                    break
            if not algun_valor:
                raise RuntimeError(f"Ningún margen da solución para el recocido "
                                   f"(orden {orden_txt}, T = {T}).")
        print(f"  SA orden {orden_txt}: listo")
    return aplicar_eleccion(pd.DataFrame(filas))


def evaluar_robustas(ev, prods, seleccion):
    """Evalúa con ruido las soluciones elegidas (semillas de reporte y ventana nominal)."""
    elegidos = seleccion[seleccion["elegido"] == True]   # noqa: E712 (columna booleana)
    filas = []
    for _, r in elegidos.iterrows():
        idx_metodo = METODOS.index(r["metodo"])
        idx_orden = NOMBRES_ORDEN.index(r["orden"])
        T = int(r["T_pp"])
        ids = [int(e) for e in str(r["escenarios_ids"]).split(";")]
        semilla = None if pd.isna(r["semilla_sa"]) else int(r["semilla_sa"])
        meta = {"orden": r["orden"], "metodo": r["metodo"], "semilla_sa": semilla,
                "margen_pp": float(r["margen_pp"])}
        filas.extend(mc.evaluar_solucion(ev, prods, ids, T, meta, mc.TIPO_EVALUACION,
                                         id_robusta(idx_metodo, idx_orden, T)))
        print(f"  Evaluada con ruido: {r['metodo']}, {r['orden']}, T = {T}, margen = {r['margen_pp']}")
    return mc.tabla_soluciones(filas)


def graficar_prob_vs_margen(sel_milp, ruta):
    """Grafica la probabilidad mínima contra el margen, una línea por T, para los dos órdenes (solución exacta)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ejes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, orden in zip(ejes, NOMBRES_ORDEN):
        sub = sel_milp[sel_milp["orden"] == orden]
        for T in T_VALORES:
            s = sub[sub["T_pp"] == T].sort_values("margen_pp")
            ax.plot(s["margen_pp"], s["P_min"], marker="o", label=f"T = {T} pp")
        ax.axhline(OBJETIVO_P, linestyle="--", color="grey")
        ax.set_title(f"Orden {orden} (cascada exacta)")
        ax.set_xlabel("Margen de seguridad (pp)")
    ejes[0].set_ylabel("P mínima de cumplir la ventana (σ = 10 %)")
    ejes[1].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def graficar_wpi_nominal_vs_robusta(prods, ev, seleccion, res_T, ruta):
    """
    Histograma del WPI simulado (σ = 10 %, ρ = 0.5) de la solución exacta sin margen y de la
    elegida con margen, para el orden R>V>VS y T = 4.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T = 4
    idx_orden = NOMBRES_ORDEN.index("R>V>VS")
    id_config = mc.CONFIGURACIONES.index((SIGMA_DISENO, 0.5))

    fila_nom = res_T.index[(res_T["orden"] == "R>V>VS") & (res_T["T_objetivo_pp"] == T)
                           & (res_T["metodo"] == "MILP exacto")][0]
    ids_nom = [int(e) for e in str(res_T.loc[fila_nom, "escenarios_ids"]).split(";")]
    rob = seleccion[(seleccion["metodo"] == "MILP") & (seleccion["orden"] == "R>V>VS")
                    & (seleccion["T_pp"] == T) & (seleccion["elegido"] == True)]   # noqa: E712
    ids_rob = [int(e) for e in str(rob["escenarios_ids"].iloc[0]).split(";")]
    id_rob = id_robusta(0, idx_orden, T)

    sim_nom = mc.simular(prods.solucion(ids_nom), SIGMA_DISENO, 0.5,
                         mc.generador(mc.TIPO_EVALUACION, int(fila_nom), id_config))
    sim_rob = mc.simular(prods.solucion(ids_rob), SIGMA_DISENO, 0.5,
                         mc.generador(mc.TIPO_EVALUACION, id_rob, id_config))
    p_nom, _, _ = mc.prob_ventana(sim_nom["WPI"], T)
    p_rob, _, _ = mc.prob_ventana(sim_rob["WPI"], T)

    lo = float(min(sim_nom["WPI"].min(), sim_rob["WPI"].min()))
    hi = float(max(sim_nom["WPI"].max(), sim_rob["WPI"].max()))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(sim_nom["WPI"], bins=60, range=(lo, hi), density=True, alpha=0.55,
            label=f"Exacta sin margen (P = {p_nom:.3f})")
    ax.hist(sim_rob["WPI"], bins=60, range=(lo, hi), density=True, alpha=0.55,
            label=f"Con margen (P = {p_rob:.3f})")
    ax.axvline(T, color="black", linestyle="--")
    ax.axvline(T + 1, color="black", linestyle="--")
    ax.set_xlabel("WPI simulado (pp)")
    ax.set_ylabel("Densidad")
    ax.set_title(f"WPI con ruido en el volumen (σ = 10 %, ρ = 0.5), orden R>V>VS, T = {T} pp")
    ax.legend()
    fig.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def main():
    inicio = time.time()
    resultados, resumen = leer_csv()
    validar(resultados, resumen)
    esc = construir_escenarios(resultados)
    ev = Evaluador(esc)
    prods = mc.Productos(resultados, esc)
    ctx = sa.Contexto(ev)
    lam = cargar_lambda()
    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    print(f"λ del recocido: {lam:.6f}")

    print("Selección del margen con la cascada exacta:")
    sel_milp = seleccionar_margen_milp(ev, prods)
    print("Selección del margen con el recocido (30 semillas por margen):")
    sel_sa = seleccionar_margen_sa(ctx, ev, prods, lam)

    seleccion = pd.concat([sel_milp, sel_sa], ignore_index=True)[COLUMNAS_SELECCION]
    for c in COLUMNAS_ENTERAS:
        seleccion[c] = seleccion[c].astype("Int64")
    seleccion.to_csv(RUTA_RESULTADOS / "mc_margen_seleccion.csv", index=False)
    print(f"Selección guardada: {len(seleccion)} filas")

    print("Evaluación con ruido de las soluciones elegidas:")
    soluciones = evaluar_robustas(ev, prods, seleccion)
    soluciones.to_csv(RUTA_RESULTADOS / "mc_margen_soluciones.csv", index=False)
    print(f"Soluciones guardadas: {len(soluciones)} filas")

    graficar_prob_vs_margen(sel_milp, RUTA_FIGURAS / "mc_ruido_prob_vs_margen.png")
    res_T = pd.read_csv(RUTA_RESULTADOS / "resultados_por_T.csv")
    graficar_wpi_nominal_vs_robusta(prods, ev, seleccion, res_T,
                                    RUTA_FIGURAS / "mc_ruido_wpi_nominal_vs_robusta.png")
    print(f"Tiempo total: {time.time() - inicio:.1f} s")


if __name__ == "__main__":
    main()
