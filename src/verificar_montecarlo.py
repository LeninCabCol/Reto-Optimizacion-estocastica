"""
Verificaciones independientes del ruido en el volumen (A1–A10) y del margen de
seguridad en la ventana del WPI (B1–B5).

Uso:
  python src/verificar_montecarlo.py ruido    pruebas A1–A10
  python src/verificar_montecarlo.py margen   pruebas B1–B5 (requiere los CSV del margen)
  python src/verificar_montecarlo.py          ambas partes, primero ruido y luego margen

Escribe las filas en results/mc_verificacion.csv. Cada parte reemplaza sus propias
filas (A* o B*) y conserva las de la otra, así que volver a correrla no duplica filas.
"""

import re
import sys

import numpy as np
import pandas as pd

import montecarlo as mc
import sa
from data import LLAVE_GRUPO, RAIZ, construir_escenarios, leer_csv, validar
from evaluate import Evaluador

RUTA_RESULTADOS = RAIZ / "results"
RUTA_VERIFICACION = RUTA_RESULTADOS / "mc_verificacion.csv"
COLUMNAS = ["prueba", "descripcion", "valor_observado", "criterio", "cumple"]
TOL_REL = 1e-9
N_SIM = mc.N_SIM


def error_rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


def fila(prueba, descripcion, valor, criterio, cumple):
    cumple = bool(cumple)
    print(f"  {prueba}: {descripcion}")
    print(f"      observado: {valor} | criterio: {criterio} | {'CUMPLE' if cumple else 'NO CUMPLE'}")
    return {"prueba": prueba, "descripcion": descripcion, "valor_observado": valor,
            "criterio": criterio, "cumple": cumple}


def cargar_base():
    resultados, resumen = leer_csv()
    validar(resultados, resumen)
    esc = construir_escenarios(resultados)
    ev = Evaluador(esc)
    prods = mc.Productos(resultados, esc)
    return resultados, esc, ev, prods


def ids_de(r):
    return [int(e) for e in str(r["escenarios_ids"]).split(";")]


def escribir(prefijo, filas):
    """Reemplaza las filas del prefijo (A o B) y conserva las demás."""
    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    if RUTA_VERIFICACION.exists():
        previas = pd.read_csv(RUTA_VERIFICACION, dtype=str, keep_default_na=False)
        previas = previas[~previas["prueba"].str.startswith(prefijo)]
    else:
        previas = pd.DataFrame(columns=COLUMNAS)
    nuevas = pd.DataFrame(filas, columns=COLUMNAS).astype({"cumple": object})
    tabla = pd.concat([previas[COLUMNAS].astype(object), nuevas], ignore_index=True)
    tabla = tabla.assign(_l=tabla["prueba"].str[0],
                         _n=tabla["prueba"].str[1:].astype(int))
    tabla = tabla.sort_values(["_l", "_n"]).drop(columns=["_l", "_n"])
    tabla.to_csv(RUTA_VERIFICACION, index=False)


# ----------------------------------------------------------------------
# Parte A: ruido en el volumen
# ----------------------------------------------------------------------
def calculo_ingenuo(resultados, grupos, ids, eps_fila, sigma):
    """
    Cálculo producto por producto con pandas, sin Productos ni Evaluador.
    El orden de las columnas de eps_fila es: grupo (orden canónico), escenario elegido,
    id_producto ascendente.
    """
    R = V = num = RM = 0.0
    col = 0
    for (idopt, terr, cat), e in zip(grupos, ids):
        mascara = ((resultados["id_optimizacion"] == idopt) & (resultados["territorio"] == terr)
                   & (resultados["categoria"] == cat) & (resultados["escenario"] == e))
        filas = resultados[mascara].sort_values("id_producto")
        vs_g = float(filas["value_share_opt"].iloc[0])
        for _, f in filas.iterrows():
            p = float(f["precio_simulado"])
            p0 = float(f["precio_base"])
            qt = float(f["volumen_opt"]) * (1.0 + sigma * eps_fila[col])
            col += 1
            ing = p * qt
            R += ing
            V += qt
            num += (p / p0 - 1.0) * ing
            RM += ing / vs_g
    return {"R": R, "V": V, "WPI": 100.0 * num / R, "VS": R / RM}


def pruebas_ruido():
    resultados, esc, ev, prods = cargar_base()
    tabla = pd.read_csv(RUTA_RESULTADOS / "resultados_por_T.csv")
    sols = [(i, ids_de(r), int(r["T_objetivo_pp"])) for i, r in tabla.iterrows()]
    grupos = list(esc.drop_duplicates("g").sort_values("g")[LLAVE_GRUPO]
                  .itertuples(index=False, name=None))
    filas = []
    print("Pruebas A (ruido en el volumen):")

    # A1: agregados de Productos frente al evaluador
    err = 0.0
    for i, ids, _ in sols:
        sol = prods.solucion(ids)
        det = ev.evaluar(ev.desde_ids(ids))
        err = max(err,
                  error_rel(sol.R_det, det["R"][0]),
                  error_rel(sol.V_det, det["V"][0]),
                  error_rel(100.0 * sol.num_det / sol.R_det, det["WPI"][0]))
    filas.append(fila("A1", "Suma por producto (Productos.solucion) frente al evaluador agregado: "
                      "R, V y WPI de las 24 soluciones", f"{err:.3e}",
                      "error relativo máximo ≤ 1e-9", err <= TOL_REL))

    # A2: con σ = 0 el ruido no mueve nada
    err = 0.0
    for i, ids, _ in sols:
        sol = prods.solucion(ids)
        det = ev.evaluar(ev.desde_ids(ids))
        eps = mc.generar_epsilon(sol.grupo, 0.5, 50, mc.generador(mc.TIPO_VERIFICACION, i, 0))
        ind = mc.indicadores_con_ruido(sol, 0.0, eps)
        for clave, real in [("R", det["R"][0]), ("V", det["V"][0]),
                            ("WPI", det["WPI"][0]), ("VS", det["VS"][0])]:
            err = max(err, float(np.max(np.abs(ind[clave] - real) / abs(real))))
    filas.append(fila("A2", "Con σ = 0 el evaluador con ruido reproduce R, V, WPI y VS deterministas",
                      f"{err:.3e}", "error relativo máximo ≤ 1e-9", err <= TOL_REL))

    # A3: cálculo ingenuo con la misma matriz de ruido
    err = 0.0
    for i in [0, 11, 23]:
        ids = sols[i][1]
        sol = prods.solucion(ids)
        eps = mc.generar_epsilon(sol.grupo, 0.5, 5, mc.generador(mc.TIPO_VERIFICACION, i, 1))
        ind = mc.indicadores_con_ruido(sol, 0.10, eps)
        for r in range(5):
            ing = calculo_ingenuo(resultados, grupos, ids, eps[r], 0.10)
            for clave in ["R", "V", "WPI", "VS"]:
                err = max(err, error_rel(ind[clave][r], ing[clave]))
    filas.append(fila("A3", "Cálculo producto por producto con pandas sobre las filas crudas, "
                      "con la misma matriz de ruido (soluciones 0, 11 y 23)", f"{err:.3e}",
                      "error relativo máximo ≤ 1e-9", err <= TOL_REL))

    # A4–A7: simulaciones de las 24 soluciones × 6 configuraciones
    regs = []
    for i, ids, T in sols:
        sol = prods.solucion(ids)
        det = ev.evaluar(ev.desde_ids(ids))
        det_wpi = 100.0 * sol.num_det / sol.R_det
        for id_config, (sigma, rho) in enumerate(mc.CONFIGURACIONES):
            sim = mc.simular(sol, sigma, rho, mc.generador(mc.TIPO_VERIFICACION, i, id_config))
            n = len(sim["R"])
            sdR, sdV, sdW = mc.momentos_analiticos(sol, sigma, rho)
            p_mc, _, _ = mc.prob_ventana(sim["WPI"], T)
            regs.append({
                "zR": (sim["R"].mean() - sol.R_det) / (sim["R"].std(ddof=1) / np.sqrt(n)),
                "zV": (sim["V"].mean() - sol.V_det) / (sim["V"].std(ddof=1) / np.sqrt(n)),
                "sesgo_VS": sim["VS"].mean() - det["VS"][0],
                "sesgo_WPI": sim["WPI"].mean() - det_wpi,
                "sdR_mc": sim["R"].std(ddof=1), "sdR_an": sdR,
                "sdV_mc": sim["V"].std(ddof=1), "sdV_an": sdV,
                "sdW_mc": sim["WPI"].std(ddof=1), "sdW_an": sdW,
                "p_mc": p_mc, "p_an": mc.prob_factible_analitica(det_wpi, sdW, T),
                "n": n,
            })
    reg = pd.DataFrame(regs)

    max_z = float(max(reg["zR"].abs().max(), reg["zV"].abs().max()))
    filas.append(fila("A4", "Linealidad: la media de R̃ y de Ṽ coincide con el valor determinista "
                      "en las 144 combinaciones (máximo |z|; sesgos de VS y WPI informativos)",
                      f"{max_z:.3f}; sesgo medio VS máx |·| = {reg['sesgo_VS'].abs().max():.3e}; "
                      f"sesgo medio WPI máx |·| = {reg['sesgo_WPI'].abs().max():.3e} pp",
                      "máx |z| ≤ 5", max_z <= 5.0))

    rel_R = (reg["sdR_mc"] / reg["sdR_an"] - 1.0).abs().max()
    rel_V = (reg["sdV_mc"] / reg["sdV_an"] - 1.0).abs().max()
    filas.append(fila("A5", "Desviación de R̃ y Ṽ: simulación frente a fórmula analítica "
                      "(144 combinaciones)", f"máx |·| R = {rel_R:.5f}; máx |·| V = {rel_V:.5f}",
                      "|·| ≤ 2 %", max(rel_R, rel_V) <= 0.02))

    rel_W = (reg["sdW_mc"] / reg["sdW_an"] - 1.0).abs().max()
    filas.append(fila("A6", "Desviación del WPI: simulación frente al método delta "
                      "(144 combinaciones)", f"máx |·| = {rel_W:.5f}", "|·| ≤ 3 %", rel_W <= 0.03))

    dif = (reg["p_mc"] - reg["p_an"]).abs()
    umbral = np.maximum(0.01, 5.0 * np.sqrt(reg["p_mc"] * (1 - reg["p_mc"]) / reg["n"]))
    n_fallas = int((dif > umbral).sum())
    filas.append(fila("A7", "Probabilidad de la ventana nominal: simulación frente a la aproximación "
                      "normal (144 combinaciones)",
                      f"máx |diferencia| = {dif.max():.5f}; combinaciones fuera del criterio = {n_fallas}",
                      "|P − P_analítica| ≤ max(0.01, 5·√(P(1−P)/n)) en todas",
                      n_fallas == 0))

    # A8: reproducibilidad
    mismo = 0
    distinto = 0
    for i, ids, _ in sols:
        sol = prods.solucion(ids)
        a = mc.generar_epsilon(sol.grupo, 0.5, 1000, mc.generador(mc.TIPO_VERIFICACION, i, 3))
        b = mc.generar_epsilon(sol.grupo, 0.5, 1000, mc.generador(mc.TIPO_VERIFICACION, i, 3))
        c = mc.generar_epsilon(sol.grupo, 0.5, 1000, mc.generador(mc.TIPO_VERIFICACION, i, 4))
        mismo += int(np.array_equal(a, b))
        distinto += int(not np.array_equal(a, c))
    filas.append(fila("A8", "Reproducibilidad: la misma semilla da los mismos números y otra "
                      "configuración da números distintos",
                      f"iguales con la misma semilla: {mismo}/{len(sols)}; "
                      f"distintos con otra configuración: {distinto}/{len(sols)}",
                      "24 de 24 en ambas", mismo == len(sols) and distinto == len(sols)))

    # A9: estructura del ruido con 100,000 filas
    i0 = 0
    sol0 = prods.solucion(sols[i0][1])
    grupo = sol0.grupo
    conteo = np.bincount(grupo)
    g_grande = int(np.argmax(conteo))
    pos_g = np.flatnonzero(grupo == g_grande)
    c1, c2 = int(pos_g[0]), int(pos_g[1])
    c3 = int(np.flatnonzero(grupo != g_grande)[0])
    peor_media = peor_sd = 0.0
    max_intra = 0.0
    max_inter = 0.0
    intra_ok = True
    nota_intra = []
    for j, rho in enumerate(mc.RHOS):
        rng = mc.generador(mc.TIPO_VERIFICACION, i0, 50 + j)
        suma = suma2 = 0.0
        total = 0
        A, B, C = [], [], []
        for _ in range(N_SIM // mc.TAMANO_BLOQUE):
            eps = mc.generar_epsilon(grupo, rho, mc.TAMANO_BLOQUE, rng)
            suma += float(eps.sum())
            suma2 += float(np.sum(eps ** 2))
            total += eps.size
            A.append(eps[:, c1])
            B.append(eps[:, c2])
            C.append(eps[:, c3])
        media = suma / total
        desv = float(np.sqrt(suma2 / total - media ** 2))
        A, B, C = np.concatenate(A), np.concatenate(B), np.concatenate(C)
        corr_intra = float(np.corrcoef(A, B)[0, 1])
        corr_inter = float(np.corrcoef(A, C)[0, 1])
        peor_media = max(peor_media, abs(media))
        peor_sd = max(peor_sd, abs(desv - 1.0))
        max_inter = max(max_inter, abs(corr_inter))
        if rho == 1.0:
            max_intra = max(max_intra, abs(corr_intra - 1.0))
            intra_ok = intra_ok and abs(corr_intra - 1.0) <= TOL_REL
            nota_intra.append(f"ρ=1: |corr − 1| = {abs(corr_intra - 1.0):.1e}")
        else:
            max_intra = max(max_intra, abs(corr_intra - rho))
            intra_ok = intra_ok and abs(corr_intra - rho) <= 0.015
            nota_intra.append(f"ρ={rho}: corr = {corr_intra:.4f}")
    cumple_a9 = (peor_media <= 0.02 and peor_sd <= 0.02 and max_inter <= 0.015 and intra_ok)
    filas.append(fila("A9", "Estructura del ruido con 100,000 filas: media y desviación agrupadas; "
                      "correlación intra-grupo = ρ e inter-grupo ≈ 0",
                      f"|media| máx = {peor_media:.5f}; |desv − 1| máx = {peor_sd:.5f}; "
                      f"|corr intra − ρ| máx = {max_intra:.5f} ({'; '.join(nota_intra)}); "
                      f"|corr inter| máx = {max_inter:.5f}",
                      "media en ±0.02, desviación en 0.98–1.02, corr intra ±0.015 (ρ = 1: ±1e-9), "
                      "corr inter ≤ 0.015", cumple_a9))

    # A10: ningún volumen simulado negativo
    ruido = pd.read_csv(RUTA_RESULTADOS / "mc_ruido_soluciones.csv")
    minimo = float(ruido["factor_volumen_min"].min())
    filas.append(fila("A10", "Ningún volumen simulado se vuelve negativo: el factor mínimo "
                      "1 + σε es positivo en todas las filas de mc_ruido_soluciones.csv",
                      f"{minimo:.6f}", "mínimo > 0", minimo > 0))
    return filas


# ----------------------------------------------------------------------
# Parte B: margen de seguridad
# ----------------------------------------------------------------------
PALABRAS_PROHIBIDAS = ["cla" + "ude", "hai" + "ku", "son" + "net", "op" + "us",
                       "plan" + "_entregable", "plan"]
PATRONES_PROHIBIDOS = ([re.compile(r"\b" + p + r"\b", re.IGNORECASE) for p in PALABRAS_PROHIBIDAS]
                       + [re.compile(r"\b" + "pa" + "so" + r"\s*\d+\b", re.IGNORECASE),
                          re.compile(r"\bsecci[oó]n\s*7\b", re.IGNORECASE)])


def pruebas_margen():
    import margen_seguridad as msg   # importación diferida: solo la parte B la necesita

    resultados, esc, ev, prods = cargar_base()
    cascada = pd.read_csv(RUTA_RESULTADOS / "cascada_exacta.csv")
    res_T = pd.read_csv(RUTA_RESULTADOS / "resultados_por_T.csv")
    seleccion = pd.read_csv(RUTA_RESULTADOS / "mc_margen_seleccion.csv")
    soluciones = pd.read_csv(RUTA_RESULTADOS / "mc_margen_soluciones.csv")
    corridas = pd.read_csv(RUTA_RESULTADOS / "sa_corridas.csv")
    lam = msg.cargar_lambda()
    filas = []
    print("Pruebas B (margen de seguridad):")

    # B1: margen 0 reproduce las soluciones previas
    m0 = seleccion[(seleccion["metodo"] == "MILP") & (seleccion["margen_pp"] == 0.0)]
    ok_milp = 0
    for _, r in m0.iterrows():
        c = cascada[(cascada["orden"] == r["orden"]) & (cascada["theta_pct"] == 10.0)
                    & (cascada["T_pp"] == r["T_pp"])]
        ok_milp += int(c["escenarios_ids"].iloc[0] == r["escenarios_ids"])
    s0 = seleccion[(seleccion["metodo"] == "SA") & (seleccion["margen_pp"] == 0.0)]
    ok_sa = 0
    for _, r in s0.iterrows():
        c = res_T[(res_T["orden"] == r["orden"]) & (res_T["T_objetivo_pp"] == r["T_pp"])
                  & res_T["metodo"].str.startswith("SA")]
        ok_sa += int(c["escenarios_ids"].iloc[0] == r["escenarios_ids"])
    cumple_b1 = (len(m0) == 12 and len(s0) == 12 and ok_milp == 12 and ok_sa == 12)
    filas.append(fila("B1", "Con margen 0, las filas MILP coinciden con la cascada exacta y las filas "
                      "SA con el recocido de referencia (θ = 10 %)",
                      f"MILP {ok_milp} de {len(m0)}; SA {ok_sa} de {len(s0)}",
                      "12 de 12 y 12 de 12", cumple_b1))

    # B2: regresión del recocido con margen 0
    casos = [("R>V>VS", 3, 0), ("R>V>VS", 5, 10), ("V>R>VS", 0, 5),
             ("V>R>VS", 2, 29), ("R>V>VS", 1, 17), ("V>R>VS", 4, 3)]
    ctx = sa.Contexto(ev)
    ok_b2 = 0
    for orden_txt, T, s in casos:
        r = sa.cascada_sa(ctx, T, msg.ORDENES[orden_txt], 0.10, lam, s)
        ref = corridas[(corridas["orden"] == orden_txt) & (corridas["theta_pct"] == 10.0)
                       & (corridas["T_pp"] == T) & (corridas["semilla"] == s)]
        ok_b2 += int(r["escenarios_ids"] == ref["escenarios_ids"].iloc[0])
    filas.append(fila("B2", "Regresión del recocido con margen 0: reproduce las corridas registradas "
                      "en 6 casos (θ = 10 %)", f"{ok_b2} de {len(casos)}", "6 de 6", ok_b2 == len(casos)))

    # B3: cada solución elegida es válida y está dentro de su ventana con margen
    elegidos = seleccion[seleccion["elegido"] == True]   # noqa: E712 (columna booleana)
    ok_b3 = 0
    for _, r in elegidos.iterrows():
        try:
            x = ev.validar_solucion(ev.desde_ids(ids_de(r)))
        except ValueError:
            continue
        wpi = float(ev.evaluar(x)["WPI"][0])
        m, T = float(r["margen_pp"]), float(r["T_pp"])
        ok_b3 += int(T + m - 1e-9 <= wpi <= T + 1 - m + 1e-9)
    filas.append(fila("B3", "Cada solución elegida tiene un escenario por grupo y su WPI exacto está "
                      "dentro de la ventana con margen", f"{ok_b3} de {len(elegidos)}",
                      "24 de 24", ok_b3 == 24 and len(elegidos) == 24))

    # B4: probabilidad mínima con semillas de reporte
    umbral = msg.OBJETIVO_P - 4.0 * np.sqrt(0.95 * 0.05 / N_SIM)
    ok_b4 = 0
    peor = 1.0
    for _, r in elegidos.iterrows():
        sub = soluciones[(soluciones["metodo"] == r["metodo"]) & (soluciones["orden"] == r["orden"])
                         & (soluciones["T_pp"] == r["T_pp"]) & (soluciones["margen_pp"] == r["margen_pp"])
                         & (soluciones["sigma_pct"] == 10.0)]
        pmin = float(sub["P_factible"].min())
        peor = min(peor, pmin)
        ok_b4 += int(pmin >= umbral or bool(r["sin_margen_suficiente"]))
    filas.append(fila("B4", "Con semillas de reporte, la probabilidad mínima (σ = 10 %) cumple el "
                      "objetivo o la fila declara falta de margen",
                      f"{ok_b4} de {len(elegidos)}; mínimo P = {peor:.5f}; umbral = {umbral:.5f}",
                      "todas (salvo sin_margen_suficiente)", ok_b4 == len(elegidos)))

    # B5: ningún archivo del repo menciona herramientas de IA ni numeración interna
    archivos = [p for p in sorted((RAIZ / "src").glob("*.py")) if p.name != "verificar_montecarlo.py"]
    archivos += sorted(RUTA_RESULTADOS.glob("*.csv"))
    archivos += [RUTA_RESULTADOS / "README.md", RAIZ / "requirements.txt"]
    coincidencias = []
    for ruta in archivos:
        texto = ruta.read_text(encoding="utf-8")
        for n_linea, linea in enumerate(texto.splitlines(), start=1):
            for patron in PATRONES_PROHIBIDOS:
                if patron.search(linea):
                    coincidencias.append(f"{ruta.name}:{n_linea}")
    filas.append(fila("B5", "Ningún archivo del repo menciona herramientas de IA ni numeración interna "
                      "de documentos de trabajo (src, results, requirements)",
                      f"{len(coincidencias)} coincidencias" + (f": {', '.join(coincidencias[:10])}"
                                                               if coincidencias else ""),
                      "0 coincidencias", len(coincidencias) == 0))
    return filas


def main():
    modo = sys.argv[1] if len(sys.argv) > 1 else "todo"
    if modo not in ("ruido", "margen", "todo"):
        raise SystemExit("Uso: python src/verificar_montecarlo.py [ruido|margen]")
    if modo in ("ruido", "todo"):
        filas = pruebas_ruido()
        escribir("A", filas)
        print("RUIDO: " + ("CUMPLE" if all(f["cumple"] for f in filas) else "NO CUMPLE"))
    if modo in ("margen", "todo"):
        filas = pruebas_margen()
        escribir("B", filas)
        print("MARGEN: " + ("CUMPLE" if all(f["cumple"] for f in filas) else "NO CUMPLE"))
    print(f"Guardado en: {RUTA_VERIFICACION}")


if __name__ == "__main__":
    main()
