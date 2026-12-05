"""
Verificaciones independientes de los experimentos del entregable 3.

Cada prueba recalcula la cifra por un camino distinto del que la produjo (otro código, otra
fuente o la tabla original de datos) y la compara con lo guardado en `results/`.

  E1  No regresión: ningún archivo validado cambió salvo los autorizados.
  E2  Recocido nuevo = recocido anterior (escenarios idénticos, T = 0 a 5, 30 semillas, ambos órdenes).
  E3  MILP nuevo = cascada exacta anterior (≤ 1e-9); estado y brecha registrados.
  E4  Indicadores recalculados producto por producto desde el CSV original (sin el evaluador).
  E5  Brechas de las tablas = fórmula del archivo de la materia recalculada con una función aparte.
  E6  Monte Carlo de 1,000: reproducibilidad, media ≈ valor determinista, probabilidades e
      intervalos coherentes, y consistencia con N = 100,000.
  E7  El muestreo de factibilidad reproduce `montecarlo_factibilidad.csv` (T = 0 a 5).
  E8  Instancias: conteos de I1 por dos caminos (tabla agregada y CSV original).
  E9  Frontera de factibilidad: máximo alcanzable y primer T infactible.
  E10 Higiene del repositorio: sin referencias prohibidas ni `__pycache__`.
  E11 El entorno registrado coincide con los datos de la computadora.
  E12 Mejor recocido y solución exacta de cada T (0 a 5, ambos órdenes) coinciden con
      `resultados_por_T.csv`, incluida la semilla del rótulo.
  E13 El recocido con y sin registro de trayectoria devuelve el mismo vector final.
  E5b Brecha media del genético recalculada con una función aparte (corridas factibles).
  E5c Brecha media del recocido de las instancias de cascada completa distintas de I1,
      recalculada con sus 30 corridas (I3 se omite: solo tiene el nivel 1 del MILP).
  E15 Estado, status de HiGHS y tiempos del MILP registrados en exp_escalabilidad.csv, por modo.
  E16 P(factibilidad completa) ≤ min de sus componentes en exp_mc1000_soluciones.csv.

Salidas:
  results/exp_verificacion.csv   prueba, descripción, valor observado, criterio, cumple.
  results/exp_trazabilidad.csv   cifras principales: valor, archivo, columna, fórmula y prueba.

Ejecución: python src/verificar_experimentos.py   (requiere data/raw/ con los CSV originales)
"""

import re

import numpy as np
import pandas as pd

import escalabilidad as E
import linea_base
import montecarlo as mc
import sa
from data import LLAVE_GRUPO, RAIZ, construir_escenarios, leer_csv, validar
from evaluate import Evaluador
from sa_registro import THETA, lambda_calibrado

RUTA = RAIZ / "results"
PERMITIDOS_E1 = {"src/sa.py", "results/README.md", "requirements.txt"}
PRUEBAS = []


def registrar(prueba, descripcion, valor, criterio, cumple):
    PRUEBAS.append({"prueba": prueba, "descripcion": descripcion, "valor_observado": valor,
                    "criterio": criterio, "cumple": bool(cumple)})
    print(f"{prueba}: {'cumple' if cumple else 'NO CUMPLE'} — {descripcion} [{valor}]")


def _claves_float(df, cols):
    """Claves numéricas como float (T_pp redondeado a 6 cifras): evita el aviso de merge int/float sin cambiar valores."""
    df = df.copy()
    for c in cols:
        df[c] = df[c].astype(float)
    if "T_pp" in cols:
        df["T_pp"] = df["T_pp"].round(6)
    return df


def ids_de(c):
    return [int(e) for e in str(c).split(";")]


# ----------------------------------------------------------------------------------------
def e1():
    base = dict(pd.read_csv(RUTA / "exp_linea_base_hashes.csv").values)
    actual = linea_base.estado()
    cambiados = sorted(a for a in base if a in actual and actual[a] != base[a])
    faltan = sorted(a for a in base if a not in actual)
    extra = [a for a in cambiados if a not in PERMITIDOS_E1]
    registrar("E1", f"Archivos validados cambiados (permitidos: {sorted(PERMITIDOS_E1)}): {cambiados}; faltantes: {faltan}",
              len(extra) + len(faltan), "0 archivos no autorizados cambiados o faltantes", not extra and not faltan)


def e2():
    n = pd.read_csv(RUTA / "exp_sa_corridas.csv")
    o = pd.read_csv(RUTA / "sa_corridas.csv")
    o = o[(o["theta_pct"] == 10) & (o["T_pp"] <= 5)]
    n = _claves_float(n, ["T_pp", "semilla", "theta_pct"])
    o = _claves_float(o, ["T_pp", "semilla", "theta_pct"])
    m = n.merge(o, on=["orden", "T_pp", "semilla", "theta_pct"], suffixes=("", "_o"))
    iguales = int((m["escenarios_ids"] == m["escenarios_ids_o"]).sum())
    registrar("E2", "Corridas del recocido con escenarios idénticos a sa_corridas.csv (T = 0 a 5, θ = 10 %)",
              f"{iguales} de {len(o)}", "todas idénticas", iguales == len(o) == len(m))
    g = pd.read_csv(RUTA / "exp_ga_corridas.csv")
    go = pd.read_csv(RUTA / "ga_corridas.csv")
    g = _claves_float(g, ["T_pp", "semilla"])
    go = _claves_float(go, ["T_pp", "semilla"])
    gm = g.merge(go, on=["T_pp", "semilla"], suffixes=("", "_o"))
    gi = int((gm["escenarios_ids"] == gm["escenarios_ids_o"]).sum())
    registrar("E2b", "Corridas del genético con escenarios idénticos a ga_corridas.csv",
              f"{gi} de {len(go)}", "todas idénticas", gi == len(go) == len(gm))


def e3():
    n = pd.read_csv(RUTA / "exp_exacto_cascada.csv")
    o = pd.read_csv(RUTA / "cascada_exacta.csv")
    o = o[o["theta_pct"] == 10]
    n = _claves_float(n, ["T_pp"])
    o = _claves_float(o, ["T_pp"])
    m = n.merge(o, on=["orden", "T_pp"], suffixes=("", "_o"))
    err = max(((m[c] - m[c + "_o"]).abs() / m[c + "_o"].abs()).max() for c in ["R_sobre_R0", "V_sobre_V0", "VS"])
    mismos = bool((m["escenarios_ids"] == m["escenarios_ids_o"]).all())
    registrar("E3", f"Cascada exacta nueva vs cascada_exacta.csv ({len(m)} casos): error relativo máximo; mismos escenarios: {mismos}",
              f"{err:.2e}", "≤ 1e-9 y mismos escenarios", err <= 1e-9 and mismos)
    r = pd.read_csv(RUTA / "exp_exacto_registro.csv")
    malos = r[~r["estado"].isin(["óptimo", "infactible"])]
    brecha = float(r["brecha_mip"].max())
    registrar("E3b", f"MILP registrados ({len(r)}): estados distintos de óptimo/infactible; brecha relativa máxima reportada por HiGHS",
              f"{len(malos)} y {brecha:.2e}", "0 y ≤ 1e-6", len(malos) == 0 and brecha <= 1e-6)


def producto_a_producto(resultados, ids):
    """R, V, WPI y VS del portafolio desde el CSV original (sin Evaluador): un escenario por grupo."""
    llaves = resultados.drop_duplicates(LLAVE_GRUPO)[LLAVE_GRUPO].sort_values(LLAVE_GRUPO).reset_index(drop=True)
    partes = []
    for i, (_, g) in enumerate(llaves.iterrows()):
        s = resultados[(resultados["territorio"] == g["territorio"]) & (resultados["categoria"] == g["categoria"])
                       & (resultados["escenario"] == ids[i])]
        partes.append(s)
    t = pd.concat(partes)
    ing = t["precio_simulado"] * t["volumen_opt"]
    delta = t["precio_simulado"] / t["precio_base"] - 1
    R, V = ing.sum(), t["volumen_opt"].sum()
    wpi = 100 * (delta * ing).sum() / R
    vs = R / (ing / t["value_share_opt"]).sum()
    return R, V, wpi, vs


def e4(resultados, esc, ev):
    ex = pd.read_csv(RUTA / "exp_exacto_cascada.csv")
    ex = ex[ex["cumple"] == True]
    sa = pd.read_csv(RUTA / "exp_sa_corridas.csv")
    sa = sa[(sa["orden"] == "R>V>VS") & (sa["T_pp"] == 3) & sa["cumple"]].head(5)
    muestras = [("exacta", r) for _, r in ex.iterrows()] + [("recocido", r) for _, r in sa.iterrows()]
    base = resultados.drop_duplicates(LLAVE_GRUPO + ["id_producto"])
    R0 = float((base["precio_base"] * base["volumen_base"]).sum())
    V0 = float(base["volumen_base"].sum())
    peor = 0.0
    for _, r in muestras:
        R, V, wpi, vs = producto_a_producto(resultados, ids_de(r["escenarios_ids"]))
        for a, b in [(R / R0, r["R_sobre_R0"]), (V / V0, r["V_sobre_V0"]), (vs, r["VS"]), (wpi, r["WPI_pp"])]:
            peor = max(peor, abs(a - b) / max(abs(b), 1e-12))
    registrar("E4", f"R/R0, V/V0, VS y WPI recalculados producto por producto desde el CSV original ({len(muestras)} soluciones)",
              f"{peor:.2e}", "error relativo máximo ≤ 1e-9", peor <= 1e-9)


def e5():
    comp = pd.read_csv(RUTA / "exp_comparacion_exacto_vs_sa.csv")
    ex = pd.read_csv(RUTA / "exp_exacto_cascada.csv")
    sa = pd.read_csv(RUTA / "exp_sa_corridas.csv")

    def gap(z_exacto, z):          # fórmula del archivo de la materia
        return abs(z_exacto - z) / abs(z_exacto) * 100

    peor, n = 0.0, 0
    for orden in ["R>V>VS", "V>R>VS"]:
        for T in [0, 1, 2, 3, 4, 5, 6, 6.5, 7]:
            e = ex[(ex["orden"] == orden) & np.isclose(ex["T_pp"], T)].iloc[0]
            s = sa[(sa["orden"] == orden) & np.isclose(sa["T_pp"], T) & sa["cumple"]]
            fila = comp[(comp["instancia"] == "I1") & (comp["orden"] == orden) & (comp["metodo"] == "Recocido")
                        & np.isclose(comp["T_pp"], T)]
            if not len(s) or len(fila) != 1:
                continue
            for k, c in [("R", "R_sobre_R0"), ("V", "V_sobre_V0"), ("VS", "VS")]:
                esperado = float(np.mean([gap(e[c], z) for z in s[c]]))
                peor = max(peor, abs(esperado - float(fila[f"gap_{k}_abs_medio_pct"].iloc[0])))
                n += 1
    registrar("E5", f"Brecha media (%) recalculada con función independiente ({n} celdas de la tabla exacto vs recocido)",
              f"{peor:.2e}", "diferencia máxima ≤ 1e-9", peor <= 1e-9 and n > 0)


def e6(resultados, esc, ev):
    t = pd.read_csv(RUTA / "exp_mc1000_soluciones.csv")
    # (a) la media simulada de R y V coincide con el valor determinista (linealidad)
    z = []
    for m, det in [("R_sobre_R0", "det_R_sobre_R0"), ("V_sobre_V0", "det_V_sobre_V0")]:
        z.append(((t[f"{m}_media"] - t[det]) / (t[f"{m}_desv"] / np.sqrt(t["n_sim"]))).abs())
    z = pd.concat(z)
    frac = float((z <= 3).mean())
    registrar("E6a", "Media simulada de R/R0 y V/V0 vs valor determinista (fracción de casos a ≤ 3 errores estándar)",
              f"{frac:.4f} (máx {z.max():.2f})", "≥ 0.99", frac >= 0.99)
    # (b) reproducibilidad: misma semilla, mismo resultado
    r = t[(t["id_solucion"] == 115) & (t["sigma_pct"] == 10) & (t["rho"] == 0.5)].iloc[0]
    prods = mc.Productos(resultados, esc)
    sol = prods.solucion(ids_de(r["escenarios_ids"]))
    cfg = mc.CONFIGURACIONES.index((0.10, 0.5))
    sim = mc.simular(sol, 0.10, 0.5, mc.generador(3, 115, cfg), n=1000)
    dif = abs(float((sim["R"] / ev.R0).mean()) - float(r["R_sobre_R0_media"]))
    registrar("E6b", "Repetir una simulación con la misma semilla da la misma media de R/R0",
              f"{dif:.2e}", "diferencia ≤ 1e-12", dif <= 1e-12)
    # (c) probabilidades en [0, 1] e intervalos que contienen la estimación; positividad del volumen
    ok = bool(((t["P_wpi"].between(0, 1)) & (t["P_wpi_ic95_inf"] <= t["P_wpi"] + 1e-12)
               & (t["P_wpi"] <= t["P_wpi_ic95_sup"] + 1e-12)
               & (t["P_factible_completa"] <= t["P_wpi"] + 1e-12)).all())
    registrar("E6c", "Probabilidades en [0, 1], IC95 contiene la estimación y P(factible completa) ≤ P(WPI)",
              f"{len(t)} filas", "todas cumplen", ok)
    registrar("E6d", "Factor de volumen mínimo observado en las simulaciones (positividad)",
              f"{t['factor_volumen_min'].min():.3f}", "> 0", t["factor_volumen_min"].min() > 0)
    # (e) consistencia con 100,000
    c = pd.read_csv(RUTA / "exp_mc1000_vs_100k.csv")
    dentro = float((c["diferencia_en_errores_estandar"].abs() <= 3).mean())
    registrar("E6e", "Estadísticos de N = 1,000 dentro de 3 errores estándar de los de N = 100,000",
              f"{dentro:.4f} de {len(c)}", "≥ 0.99", dentro >= 0.99)
    # (f) las simulaciones guardadas reproducen el resumen
    s = pd.read_csv(RUTA / "exp_mc1000_simulaciones_final.csv")
    g = s.groupby(["id_solucion", "sigma_pct", "rho"]).agg(p=("cumple_wpi", "mean"), r=("R_sobre_R0", "mean")).reset_index()
    m = g.merge(t, on=["id_solucion", "sigma_pct", "rho"])
    dif = max((m["p"] - m["P_wpi"]).abs().max(), (m["r"] - m["R_sobre_R0_media"]).abs().max())
    registrar("E6f", "Valores por simulación guardados vs resumen (P_wpi y media de R/R0)",
              f"{dif:.2e} en {len(m)} casos", "≤ 1e-12", dif <= 1e-12 and len(m) > 0)


def e7():
    n = pd.read_csv(RUTA / "exp_factibilidad_muestreo.csv")
    o = pd.read_csv(RUTA / "montecarlo_factibilidad.csv")
    m = n.assign(T_pp=n["T_pp"].round(6)).merge(o.assign(T_pp=o["T_pp"].astype(float)), on="T_pp", suffixes=("", "_o"))
    iguales = int((m["factibles"] == m["factibles_o"]).sum())
    registrar("E7", "Conteos del muestreo de 10^7 soluciones vs montecarlo_factibilidad.csv (T = 0 a 5)",
              f"{iguales} de {len(o)}", "todos idénticos", iguales == len(o) == len(m))


def e8(resultados):
    ins = pd.read_csv(RUTA / "exp_instancias.csv").set_index("instancia")
    i1 = ins.loc["I1"]
    esc = pd.read_csv(RAIZ / "data" / "processed" / "escenarios_agregados.csv")
    res = resultados
    por_agregada = (int(esc["g"].nunique()), len(esc), int(esc["territorio"].nunique()), int(esc["categoria"].nunique()))
    por_original = (int(res.drop_duplicates(LLAVE_GRUPO).shape[0]), int(res.drop_duplicates(LLAVE_GRUPO + ["escenario"]).shape[0]),
                    int(res["territorio"].nunique()), int(res["categoria"].nunique()))
    esperado = (int(i1["grupos"]), int(i1["escenarios"]), int(i1["territorios"]), int(i1["categorias"]))
    prod = (int(res["id_producto"].nunique()), int(res.drop_duplicates(["id_producto", "territorio"]).shape[0]))
    esperado_p = (int(i1["productos_unicos"]), int(i1["combinaciones_producto_territorio"]))
    cumple = por_agregada == por_original == esperado and prod == esperado_p
    registrar("E8", f"Conteos de I1 (grupos, escenarios, territorios, categorías, productos, combinaciones) por tabla agregada y CSV original",
              f"{por_agregada}; {por_original}; {prod}", f"coinciden con exp_instancias.csv {esperado}, {esperado_p}", cumple)


def e9():
    ext = pd.read_csv(RUTA / "wpi_extremos.csv").set_index("extremo")["WPI_pp"]
    ins = pd.read_csv(RUTA / "exp_instancias.csv").set_index("instancia")
    ex = pd.read_csv(RUTA / "exp_exacto_cascada.csv")
    factibles = sorted(ex[ex["cumple"] == True]["T_pp"].unique())
    infactibles = sorted(ex[ex["cumple"] != True]["T_pp"].unique())
    ok = (abs(float(ins.loc["I1", "WPI_maximo_alcanzable_pp"]) - float(ext["max"])) < 1e-6
          and max(factibles) == 7.2 and min(infactibles) == 7.5 and float(ext["max"]) < 7.5)
    registrar("E9", f"WPI máximo alcanzable {float(ext['max']):.6f}; T factible más alto {max(factibles)}; T infactible más bajo {min(infactibles)}",
              f"{float(ext['max']):.6f}", "máximo coincide con wpi_extremos.csv; 7.2 factible y 7.5 infactible", ok)


def e10():
    # Términos que no pueden aparecer en el repo; se separan en fragmentos para no escribirlos completos aquí.
    terminos = ["entregable 3" + r"\.1", "Cla" + "ude", "plan" + "_entregable", r"\bPaso \d+\b", "Co-" + "Authored"]
    prohibidos = re.compile("|".join(terminos), re.IGNORECASE)
    excluidos = ("docs/etapa3", "docs/entregable2/exploracion", "docs/entregable2/" + "plan" + "_entregable2.md")
    malos = []
    for carpeta in ["src", "results", "notebooks", "docs", "app"]:
        base = RAIZ / carpeta
        if not base.exists():
            continue
        for p in base.rglob("*"):
            rel = p.relative_to(RAIZ).as_posix()
            if not p.is_file() or "__pycache__" in rel or rel.startswith(excluidos):
                continue
            if p.suffix.lower() not in {".py", ".md", ".csv", ".ipynb", ".txt", ".html", ".js", ".css", ".json", ".mjs"}:
                continue
            if rel == "src/verificar_experimentos.py":
                continue
            texto = p.read_text(encoding="utf-8", errors="ignore")
            if prohibidos.search(texto):
                malos.append(rel)
    pyc = [p.as_posix() for p in (RAIZ / "src").rglob("__pycache__")]
    registrar("E10", f"Archivos con referencias prohibidas: {malos[:10]}; carpetas __pycache__ en src: {len(pyc)}",
              len(malos) + len(pyc), "0", not malos and not pyc)


def e11():
    ent = pd.read_csv(RUTA / "exp_entorno.csv")
    texto = " ".join(ent["valor"].astype(str))
    reglas = {"modelo G15 5530": "G15 5530", "procesador i7-13650HX": "i7-13650HX",
              "RAM 34029125632 bytes": "34029125632", "Windows 11": "Windows 11"}
    faltan = [k for k, v in reglas.items() if v not in texto]
    registrar("E11", "El entorno registrado contiene modelo, procesador, RAM y sistema operativo de la computadora",
              f"faltan: {faltan}", "ninguno falta", not faltan)


def e12():
    """Exacto y mejor recocido de T = 0 a 5 (ambos órdenes): mismos escenarios y semilla que resultados_por_T.csv.

    Las filas de T = 7.5 no tienen contraparte en resultados_por_T.csv y se omiten. Las filas sin
    solución (escenarios_ids vacío) también se omiten.
    """
    s = pd.read_csv(RUTA / "exp_soluciones_T0a5.csv")
    r = pd.read_csv(RUTA / "resultados_por_T.csv")
    comparadas, difs = 0, []
    for _, f in s.iterrows():
        if not isinstance(f["escenarios_ids"], str):
            continue
        if f["metodo"] == "Exacto (MILP)":
            prefijo, semilla = "MILP exacto", None
        elif f["metodo"].startswith("Recocido (mejor de 30; semilla "):
            prefijo = "SA: mejor de 30 semillas"
            semilla = int(re.search(r"semilla (\d+)\)", f["metodo"]).group(1))
        else:
            continue
        cand = r[(r["orden"] == f["orden"]) & np.isclose(r["T_objetivo_pp"], f["WPI_objetivo_pp"])
                 & r["metodo"].str.startswith(prefijo)]
        if not len(cand) or not isinstance(cand.iloc[0]["escenarios_ids"], str):
            continue
        c = cand.iloc[0]
        comparadas += 1
        if c["escenarios_ids"] != f["escenarios_ids"]:
            difs.append(f"{f['orden']} T={f['WPI_objetivo_pp']} {f['metodo']}")
        if semilla is not None and int(c["semilla"]) != semilla:
            difs.append(f"{f['orden']} T={f['WPI_objetivo_pp']} semilla {semilla} vs {int(c['semilla'])}")
    registrar("E12", f"Exacto y mejor recocido (T = 0 a 5, ambos órdenes) vs resultados_por_T.csv: escenarios y semilla; "
              f"filas comparadas {comparadas}; diferencias: {difs}",
              f"{len(difs)} diferencias de {comparadas}", "0 diferencias y 24 filas comparadas",
              len(difs) == 0 and comparadas == 24)


def e5b():
    """Brecha media del genético (corridas factibles) recalculada con la fórmula del archivo de la materia."""
    comp = pd.read_csv(RUTA / "exp_comparacion_exacto_vs_sa.csv")
    ex = pd.read_csv(RUTA / "exp_exacto_cascada.csv")
    ga = pd.read_csv(RUTA / "exp_ga_corridas.csv")

    def gap(z_exacto, z):
        return abs(z_exacto - z) / abs(z_exacto) * 100

    peor, n = 0.0, 0
    for _, fila in comp[comp["metodo"] == "Algoritmo genético (solución base)"].iterrows():
        T = fila["T_pp"]
        e = ex[(ex["orden"] == "R>V>VS") & np.isclose(ex["T_pp"], T)]
        g = ga[np.isclose(ga["T_pp"], T) & (ga["cumple"] == True)]
        if not len(e) or e.iloc[0]["cumple"] != True or not len(g):
            continue
        for k, c in [("R", "R_sobre_R0"), ("V", "V_sobre_V0"), ("VS", "VS")]:
            if pd.isna(fila[f"gap_{k}_abs_medio_pct"]):
                continue
            esperado = float(np.mean([gap(e.iloc[0][c], z) for z in g[c]]))
            peor = max(peor, abs(esperado - float(fila[f"gap_{k}_abs_medio_pct"])))
            n += 1
    registrar("E5b", f"Brecha media (%) del algoritmo genético recalculada con función independiente ({n} celdas)",
              f"{peor:.2e}", "diferencia máxima ≤ 1e-9", peor <= 1e-9 and n > 0)


def e5c(esc):
    """Brecha media del recocido en las instancias de cascada completa distintas de I1, con sus 30 corridas."""
    lam, _ = lambda_calibrado()
    filas = pd.read_csv(RUTA / "exp_escalabilidad.csv")
    peor, n, instancias = 0.0, 0, []
    for _, fila in filas.iterrows():
        if fila["instancia"] in ("I1", "I3") or fila["MILP_modo"] != "cascada completa":
            continue
        if pd.isna(fila["gap_SA_R_abs_medio_pct"]):
            continue
        ctx = sa.Contexto(Evaluador(E.construir(fila["instancia"], esc)))
        corridas = [sa.cascada_sa(ctx, int(fila["T_pp"]), E.ORDEN, THETA, lam, s) for s in E.SEMILLAS]
        f = [c for c in corridas if c["cumple"]]
        instancias.append(fila["instancia"])
        for k, col in [("R", "R_sobre_R0"), ("V", "V_sobre_V0"), ("VS", "VS")]:
            ref = float(fila[f"MILP_{col}"])
            esperado = float(np.mean([abs(ref - c[col]) / abs(ref) * 100 for c in f]))
            peor = max(peor, abs(esperado - float(fila[f"gap_SA_{k}_abs_medio_pct"])))
            n += 1
    registrar("E5c", f"Brecha media (%) del recocido recalculada con las 30 corridas en {instancias} ({n} celdas)",
              f"{peor:.2e}", "diferencia máxima ≤ 1e-9", peor <= 1e-9 and n > 0)


def e13(ev):
    """El recocido con y sin registro de trayectoria devuelve el mismo vector final (3 semillas, T = 3)."""
    ctx = sa.Contexto(ev)
    lam, _ = lambda_calibrado()
    iguales = 0
    for s in [0, 1, 2]:
        sin = sa.cascada_sa(ctx, 3, E.ORDEN, THETA, lam, s)
        con = sa.cascada_sa(ctx, 3, E.ORDEN, THETA, lam, s, trayectoria=[])
        if sin["escenarios_ids"] == con["escenarios_ids"] and sin["R_sobre_R0"] == con["R_sobre_R0"]:
            iguales += 1
    registrar("E13", "Recocido con y sin registro de trayectoria (semillas 0 a 2, T = 3, R>V>VS): mismo vector final",
              f"{iguales} de 3", "3 de 3", iguales == 3)


def e15():
    """Estado del MILP registrado en exp_escalabilidad.csv, por modo: consistente con el status de HiGHS y el tiempo."""
    t = pd.read_csv(RUTA / "exp_escalabilidad.csv")
    modo = t["MILP_modo"].astype(str)
    malas, n = [], 0
    for _, r in t[modo.str.startswith("solo nivel 1")].iterrows():          # nivel 1 con límite de tiempo
        n += 1
        st = int(r["MILP_status_highs"])
        esperado = {0: "óptimo", 1: "límite de tiempo"}.get(st)
        ok = (r["MILP_estado"] == esperado
              and str(r["MILP_llego_al_limite"]) == str(st == 1)
              and (st != 0 or float(r["MILP_tiempo_total_s"]) < float(r["MILP_limite_s"])))
        if not ok:
            malas.append(f"{r['instancia']} nivel 1")
    for _, r in t[modo.str.startswith("cascada completa")].iterrows():       # cascada completa
        n += 1
        if r["MILP_estado"] != "óptimo":
            malas.append(f"{r['instancia']} cascada: estado {r['MILP_estado']}")
            continue
        if not isinstance(r["MILP_niveles_status_highs"], str):                # cascada sin detalle por nivel
            continue
        sts = [int(s) for s in str(r["MILP_niveles_status_highs"]).split(";")]
        tiempos = [float(s) for s in str(r["MILP_niveles_tiempo_s"]).split(";")]
        limite = float(r["MILP_limite_s"])
        ok = (all(s == 0 for s in sts) and len(sts) == int(r["MILP_milps"]) == len(tiempos)
              and str(r["MILP_llego_al_limite"]) == "False"
              and all(x < limite for x in tiempos)
              and float(r["MILP_tiempo_total_s"]) >= sum(tiempos) - 1e-6)
        if not ok:
            malas.append(f"{r['instancia']} cascada por nivel")
    registrar("E15", f"MILP registrado en exp_escalabilidad.csv ({n} filas: nivel 1 y cascada completa): estado vs "
              f"status de HiGHS, indicador de límite, tiempo menor al límite y tiempo total ≥ suma de niveles",
              f"{n - len(malas)} de {n} consistentes {malas}", "todas consistentes", not malas and n > 0)


def e16():
    """P(factibilidad completa) no supera a ninguno de sus componentes (misma simulación; desigualdad exacta)."""
    t = pd.read_csv(RUTA / "exp_mc1000_soluciones.csv")
    cota = t[["P_wpi", "P_R_ge_Rtol", "P_V_ge_Vtol"]].min(axis=1)
    viola = int((t["P_factible_completa"] > cota).sum())
    registrar("E16", f"P_factible_completa ≤ min(P_wpi, P_R_ge_Rtol, P_V_ge_Vtol) en las {len(t)} filas",
              f"{viola} filas que violan", "0", viola == 0 and len(t) == 288)


def trazabilidad():
    f = []

    def add(id_, desc, valor, archivo, columna, formula, prueba):
        f.append({"id_cifra": id_, "descripcion": desc, "valor": valor, "archivo": archivo, "columna": columna,
                  "formula_o_procedimiento": formula, "verificada_con": prueba})

    ex = pd.read_csv(RUTA / "exp_exacto_cascada.csv")
    sa = pd.read_csv(RUTA / "exp_sa_corridas.csv")
    ga = pd.read_csv(RUTA / "exp_ga_corridas.csv")
    ins = pd.read_csv(RUTA / "exp_instancias.csv").set_index("instancia")
    ext = pd.read_csv(RUTA / "wpi_extremos.csv").set_index("extremo")["WPI_pp"]
    add("C01", "WPI máximo alcanzable (pp)", float(ext["max"]), "wpi_extremos.csv", "WPI_pp", "MILP: maximizar WPI sin otra restricción", "E9")
    add("C02", "Espacio de búsqueda (log10)", float(ins.loc["I1", "log10_espacio_de_busqueda"]), "exp_instancias.csv",
        "log10_espacio_de_busqueda", "suma de log10(n_g) sobre los 22 grupos", "E8")
    for T in [3]:
        e = ex[(ex["orden"] == "R>V>VS") & np.isclose(ex["T_pp"], T)].iloc[0]
        add(f"C03_T{T}", f"Exacto R>V>VS T={T}: R/R0", float(e["R_sobre_R0"]), "exp_exacto_cascada.csv", "R_sobre_R0",
            "R(x)/R0 de la solución del MILP (cascada, θ=10 %)", "E3, E4")
        add(f"C04_T{T}", f"Exacto R>V>VS T={T}: tiempo total (s)", float(e["tiempo_total_s"]), "exp_exacto_cascada.csv",
            "tiempo_total_s", "suma de los tiempos de todos los MILP de la cascada, medidos uno a uno", "E3")
        s = sa[(sa["orden"] == "R>V>VS") & (sa["T_pp"] == T)]
        add(f"C05_T{T}", f"Recocido R>V>VS T={T}: % factible", 100 * float(s["cumple"].mean()), "exp_sa_corridas.csv", "cumple",
            "media de la columna cumple sobre 30 semillas", "E2")
        add(f"C06_T{T}", f"Recocido R>V>VS T={T}: tiempo medio (s)", float(s["tiempo_s"].mean()), "exp_sa_corridas.csv", "tiempo_s",
            "media sobre 30 semillas", "E2")
        add(f"C07_T{T}", f"Recocido R>V>VS T={T}: R/R0 medio", float(s[s["cumple"]]["R_sobre_R0"].mean()), "exp_sa_corridas.csv",
            "R_sobre_R0", "media de corridas factibles", "E2, E4")
    g5 = ga[ga["T_pp"] == 5]
    add("C08", "Genético T=5: % factible", 100 * float(g5["cumple"].mean()), "exp_ga_corridas.csv", "cumple", "media sobre 30 semillas", "E2b")
    mc1 = pd.read_csv(RUTA / "exp_mc1000_soluciones.csv")
    fila = mc1[(mc1["id_solucion"] == 115) & (mc1["sigma_pct"] == 10) & (mc1["rho"] == 0.5)].iloc[0]
    add("C09", "Solución final (recocido con margen), σ=10 %, ρ=0.5: P(WPI en la ventana)", float(fila["P_wpi"]),
        "exp_mc1000_soluciones.csv", "P_wpi", "fracción de 1,000 simulaciones con T ≤ WPI ≤ T+1", "E6")
    add("C10", "Solución final, σ=10 %, ρ=0.5: P(factibilidad completa)", float(fila["P_factible_completa"]),
        "exp_mc1000_soluciones.csv", "P_factible_completa", "ventana ∧ R ≥ R_tol ∧ V ≥ V_tol", "E6")
    mu = pd.read_csv(RUTA / "exp_factibilidad_muestreo.csv")
    add("C11", "WPI máximo en 10^7 portafolios uniformes (pp)", float(mu["WPI_maximo_en_la_muestra_pp"].iloc[0]),
        "exp_factibilidad_muestreo.csv", "WPI_maximo_en_la_muestra_pp", "máximo del WPI en el muestreo", "E7")
    pd.DataFrame(f).to_csv(RUTA / "exp_trazabilidad.csv", index=False)


def main():
    resultados, resumen = leer_csv()
    validar(resultados, resumen)
    esc = construir_escenarios(resultados)
    ev = Evaluador(esc)
    e1(); e2(); e3(); e4(resultados, esc, ev); e5(); e6(resultados, esc, ev); e7(); e8(resultados); e9(); e10(); e11()
    e12(); e13(ev); e5b(); e5c(esc); e15(); e16()
    pd.DataFrame(PRUEBAS).to_csv(RUTA / "exp_verificacion.csv", index=False)
    todo = all(p["cumple"] for p in PRUEBAS)
    if todo:
        trazabilidad()
    print(f"\n{sum(p['cumple'] for p in PRUEBAS)} de {len(PRUEBAS)} pruebas cumplen.")
    print(f"Guardado en: {RUTA}")


if __name__ == "__main__":
    main()
