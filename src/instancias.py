"""
Tabla de instancias que se usan en los experimentos.

Instancias:
  I1  los datos reales completos (22 grupos territorio–categoría).
  I2  réplica sintética 10× (no son datos de Arca): `escala.replicar`, semilla 20261128.
  I3  réplica sintética 100× (tampoco son datos de Arca).
  S*  subinstancias reales: subconjuntos de grupos de I1 (por territorio o por categoría).
      Sirven para ver el efecto del número de territorios, categorías, productos y
      escenarios sin inventar datos.

Definiciones:
  * Variables de decisión: una binaria por escenario (x_{g,s}).
  * Restricciones efectivas del MILP: nivel 1 = G + 2 (un escenario por grupo y las dos
    cotas de la ventana de WPI); nivel 2 = G + 3 (más el piso del primer indicador);
    nivel 3 = G + 4 (más el piso del segundo).
  * Parámetros: 4 por escenario (R, V, num, RM), 3 bases por grupo (R0_g, V0_g, RM0_g) y
    3 escalares de decisión (T, θ y el orden de prioridad), es decir 4·n + 3·G + 3.
  * Combinación producto–territorio: un producto dentro de un grupo territorio–categoría.
  * Producto "no optimizado": el de la situación base, con `precio_base` y `volumen_base`.
    Una combinación queda no optimizada en una solución si su precio recomendado es igual
    a `precio_base`. Aquí solo se reporta cuáles nunca cambian de precio en ningún escenario
    (columna `combinaciones_nunca_cambian`); la cifra de cada solución se calcula al armar
    la solución final.
  * Las réplicas sintéticas multiplican los grupos, las combinaciones y los territorios
    (son copias); los productos únicos siguen siendo los 182 de los datos reales.

Ejecución: python src/instancias.py   (escribe results/exp_instancias.csv)
"""

import math

import numpy as np
import pandas as pd

from data import LLAVE_GRUPO, RAIZ, construir_escenarios, leer_csv, validar
from escala import SEMILLA_REPLICAS, replicar
from evaluate import Evaluador
from factibilidad import es_factible, wpi_extremo

RUTA_SALIDA = RAIZ / "results" / "exp_instancias.csv"
TOL_CAMBIO = 1e-9
T_PRUEBA_SINTETICA = 3
T_REAL = "0, 1, 2, 3, 4, 5 (frontera: 6, 6.5, 7, 7.2, 7.5)"

# Subinstancias reales: nombre → (territorios o None, categorías o None)
SUBINSTANCIAS = {
    "S1_TERR_A": (["TERR_A"], None),
    "S2_TERR_A_a_C": (["TERR_A", "TERR_B", "TERR_C"], None),
    "S3_TERR_A_a_E": (["TERR_A", "TERR_B", "TERR_C", "TERR_D", "TERR_E"], None),
    "S4_TERR_F": (["TERR_F"], None),
    "S5_CAT_A": (None, ["CAT_A"]),
    "S6_CAT_A_B": (None, ["CAT_A", "CAT_B"]),
}


def subinstancia(esc, territorios=None, categorias=None):
    """Se queda con un subconjunto de grupos de la tabla de escenarios y vuelve a numerar g desde 0."""
    sel = pd.Series(True, index=esc.index)
    if territorios is not None:
        sel &= esc["territorio"].isin(territorios)
    if categorias is not None:
        sel &= esc["categoria"].isin(categorias)
    sub = esc[sel].copy()
    nuevo = {g: i for i, g in enumerate(sorted(sub["g"].unique()))}
    sub["g"] = sub["g"].map(nuevo)
    return sub.sort_values(["g", "escenario"]).reset_index(drop=True)


def cambios_por_combinacion(resultados):
    """Dice, para cada combinación (territorio, categoría, producto), si cambia de precio en algún escenario."""
    r = resultados.copy()
    r["sube"] = (r["precio_simulado"] / r["precio_base"] - 1).abs() > TOL_CAMBIO
    return r.groupby(LLAVE_GRUPO + ["id_producto"])["sube"].any().reset_index()


def fila_instancia(nombre, tipo, esc, resultados, k=1, T=None, grupos_reales=None):
    """
    Una fila de la tabla. `esc` es la tabla de escenarios de la instancia (con las réplicas
    ya armadas si k > 1). `resultados` son las filas crudas de los grupos reales que la
    componen; en las réplicas los conteos se repiten k veces.
    """
    ev = Evaluador(esc)
    G, n = ev.G, len(ev.R)
    x_max, wpi_max = wpi_extremo(ev, maximizar=True)
    _, wpi_min = wpi_extremo(ev, maximizar=False)
    cambia = cambios_por_combinacion(resultados)
    combinaciones = len(cambia) * k
    optimizadas = int(cambia["sube"].sum()) * k
    n_por_grupo = esc.groupby("g").size()
    n_territorios = esc["territorio"].nunique() * k
    n_categorias = esc["categoria"].nunique() * k      # cada copia cuenta como categorías nuevas
    return {
        "instancia": nombre,
        "tipo": tipo,
        "sintetica": tipo.startswith("sintética"),
        "territorios": n_territorios,
        "categorias": n_categorias,
        "grupos": G,
        "productos_unicos": int(resultados["id_producto"].nunique()),
        "combinaciones_producto_territorio": combinaciones,
        "combinaciones_con_cambio_de_precio_en_algun_escenario": optimizadas,
        "combinaciones_nunca_cambian": combinaciones - optimizadas,
        "escenarios": n,
        "escenarios_por_categoria_promedio": round(n / n_categorias, 3),
        "escenarios_por_grupo_promedio": round(n / G, 3),
        "escenarios_por_grupo_min": int(n_por_grupo.min()),
        "escenarios_por_grupo_max": int(n_por_grupo.max()),
        "variables_binarias": n,
        "restricciones_nivel1": G + 2,
        "restricciones_nivel2": G + 3,
        "restricciones_nivel3": G + 4,
        "parametros": 4 * n + 3 * G + 3,
        "log10_espacio_de_busqueda": round(float(np.log10(n_por_grupo.to_numpy(float)).sum()), 8),
        "WPI_maximo_alcanzable_pp": round(wpi_max, 6),
        "WPI_minimo_alcanzable_pp": round(wpi_min, 6),
        "T_experimento": T,
        "R0": ev.R0,
        "V0": ev.V0,
        "VS0": ev.VS0,
        "nota": ("datos reales" if not tipo.startswith("sintética")
                 else "réplicas sintéticas (semilla %d); NO son datos de Arca" % SEMILLA_REPLICAS),
    }


def eligir_T_subinstancia(esc_sub):
    """El mayor T entero de {3, 2, 1, 0} cuya ventana [T, T+1] tiene solución factible."""
    ev = Evaluador(esc_sub)
    for T in [3, 2, 1, 0]:
        if es_factible(ev, T):
            return T
    return None


def main():
    resultados, resumen = leer_csv()
    validar(resultados, resumen)
    esc = construir_escenarios(resultados)
    filas = []

    filas.append(fila_instancia("I1", "real", esc, resultados, T=T_REAL))
    for nombre, k in [("I2", 10), ("I3", 100)]:
        filas.append(fila_instancia(nombre, f"sintética {k}x", replicar(esc, k), resultados,
                                    k=k, T=T_PRUEBA_SINTETICA))

    for nombre, (terr, cat) in SUBINSTANCIAS.items():
        sub = subinstancia(esc, terr, cat)
        llaves = sub[LLAVE_GRUPO].drop_duplicates()
        res_sub = resultados.merge(llaves, on=LLAVE_GRUPO, how="inner")
        T = eligir_T_subinstancia(sub)
        filas.append(fila_instancia(nombre, "real (subinstancia)", sub, res_sub, T=T))

    tabla = pd.DataFrame(filas)
    RUTA_SALIDA.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(RUTA_SALIDA, index=False)
    pd.set_option("display.width", 250)
    print(tabla.drop(columns=["nota", "tipo", "R0", "V0", "VS0"]).T.to_string())
    print(f"\nEspacio de búsqueda I1: 10^{tabla.loc[0, 'log10_espacio_de_busqueda']}"
          f" = {10 ** (tabla.loc[0, 'log10_espacio_de_busqueda'] % 1):.4f} x 10^"
          f"{math.floor(tabla.loc[0, 'log10_espacio_de_busqueda'])}")
    print(f"Guardado en: {RUTA_SALIDA}")


if __name__ == "__main__":
    main()
