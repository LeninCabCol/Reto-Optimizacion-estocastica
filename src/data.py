"""
Datos (Entregable 2, método jerárquico).

Lee los dos CSV del reto (copias en data/raw/, que no se tocan), revisa que
tengan la estructura esperada y resume cada escenario de precio en los
indicadores del portafolio:

    R  = Σ_i p_i,s · q_i,s           (ingreso del escenario, decisión D1)
    V  = Σ_i q_i,s                   (volumen del escenario)
    num = Σ_i δ_i,s · p_i,s · q_i,s  (numerador del WPI, decisión D1b)
    δ  = p_i,s / p⁰_i − 1
    RM = R / VS                      (mercado estimado, decisión D4)

También calcula los valores base de cada grupo (con precio_base y volumen_base):
R0_g, V0_g, VS0_g y RM0_g.

Los grupos van en orden alfabético por (id_optimizacion, territorio, categoria) y
ese es el orden del vector x en todo el proyecto. El índice `g` va de 0 a G−1.
Dentro de cada grupo, los escenarios se ordenan por el ID `escenario`.

Salida: data/processed/escenarios_agregados.csv (una fila por escenario).

Ejecución: python src/data.py   (desde la carpeta del repo)
"""

from pathlib import Path

import numpy as np
import pandas as pd

# Las rutas salen de la ubicación de este archivo para que el script corra desde cualquier carpeta
RAIZ = Path(__file__).resolve().parents[1]
RUTA_RESULTADOS = RAIZ / "data" / "raw" / "Resultados de Optimizacion.csv"
RUTA_RESUMEN = RAIZ / "data" / "raw" / "Resumen de Escenarios.csv"
RUTA_SALIDA = RAIZ / "data" / "processed" / "escenarios_agregados.csv"

# Llaves de grupo y de escenario
LLAVE_GRUPO = ["id_optimizacion", "territorio", "categoria"]
LLAVE_ESCENARIO = LLAVE_GRUPO + ["escenario"]

# Por debajo de este valor se considera que el escenario no cambia ningún precio (escenario base, D7)
TOL_CAMBIO = 1e-9

# Cifras que tiene que reproducir la construcción; main() las compara al final
ACEPTACION = {
    "grupos": 22,
    "escenarios": 6535,
    "R0": 1490099691.33,
    "V0": 12700427.83,
    "VS0": 0.60212,
}


def leer_csv():
    """Lee los dos CSV crudos. No modifica los archivos originales."""
    resultados = pd.read_csv(RUTA_RESULTADOS)
    resumen = pd.read_csv(RUTA_RESUMEN)
    return resultados, resumen


def validar(resultados, resumen):
    """
    Revisa que los datos tengan la estructura esperada. Si algo no cuadra,
    lanza un ValueError que dice qué fue.
    """
    # 1. Que no falte nada en las columnas que usamos
    columnas = ["precio_base", "precio_simulado", "volumen_base", "volumen_opt",
                "value_share_base", "value_share_opt"]
    if resultados[columnas].isna().any().any():
        raise ValueError("Hay valores NaN en las columnas numéricas de Resultados.")

    # 2. Que no haya filas repetidas de producto × escenario dentro de un grupo
    dup = resultados.duplicated(LLAVE_ESCENARIO + ["id_producto"]).sum()
    if dup != 0:
        raise ValueError(f"Hay {dup} filas duplicadas producto × escenario.")

    # 3. El Value Share debe ser el mismo en todo el escenario y mayor que cero
    vs_unicos = resultados.groupby(LLAVE_ESCENARIO)["value_share_opt"].nunique().max()
    if vs_unicos > 1:
        raise ValueError("value_share_opt no es constante dentro de algún escenario.")
    if (resultados["value_share_opt"] <= 0).any():
        raise ValueError("Hay value_share_opt ≤ 0 (el mercado estimado no se puede calcular).")

    # 4. value_share_base debe ser el mismo en todo el grupo
    vs0_unicos = resultados.groupby(LLAVE_GRUPO)["value_share_base"].nunique().max()
    if vs0_unicos > 1:
        raise ValueError("value_share_base no es constante dentro de algún grupo.")

    # 5. precio_base y volumen_base no deben cambiar entre escenarios del mismo grupo
    #    (si no, el ingreso base del grupo dependería del escenario)
    for col in ["precio_base", "volumen_base"]:
        n = resultados.groupby(LLAVE_GRUPO + ["id_producto"])[col].nunique().max()
        if n > 1:
            raise ValueError(f"{col} no es constante por producto dentro de un grupo.")

    # 6. Todos los escenarios de un grupo traen los mismos productos
    conjuntos = resultados.groupby(LLAVE_ESCENARIO)["id_producto"].apply(frozenset)
    conjuntos = conjuntos.reset_index(name="productos")
    n_conj = conjuntos.groupby(LLAVE_GRUPO)["productos"].nunique().max()
    if n_conj > 1:
        raise ValueError("Hay grupos cuyos escenarios no tienen los mismos productos.")

    # 7. Resumen de Escenarios tiene que traer las mismas llaves de escenario
    llaves_res = set(map(tuple, resultados[["territorio", "categoria", "escenario"]]
                         .drop_duplicates().itertuples(index=False, name=None)))
    llaves_sum = set(map(tuple, resumen[["territorio", "categoria", "escenario"]]
                         .itertuples(index=False, name=None)))
    if llaves_res != llaves_sum:
        raise ValueError("Las llaves (territorio, categoria, escenario) no coinciden "
                         "entre Resultados y Resumen de Escenarios.")


def construir_escenarios(resultados):
    """
    Pasa la tabla producto × escenario a una fila por escenario y calcula los
    valores base de cada grupo. Devuelve un DataFrame en el orden de los grupos
    descrito arriba.
    """
    r = resultados.copy()

    # Cambio relativo de precio de cada producto (δ) y sus términos del ingreso
    r["delta"] = r["precio_simulado"] / r["precio_base"] - 1
    r["abs_delta"] = r["delta"].abs()
    r["ingreso"] = r["precio_simulado"] * r["volumen_opt"]          # p·q (escenario)
    r["num_i"] = r["delta"] * r["ingreso"]                          # δ·p·q
    r["ingreso_base"] = r["precio_base"] * r["volumen_base"]        # p⁰·q⁰ (base)

    # Una fila por escenario
    esc = r.groupby(LLAVE_ESCENARIO, sort=True).agg(
        R=("ingreso", "sum"),
        V=("volumen_opt", "sum"),
        num=("num_i", "sum"),
        VS=("value_share_opt", "first"),
        max_abs_delta=("abs_delta", "max"),
        n_productos=("id_producto", "count"),
    ).reset_index()
    # Escenario base (D7): ningún producto cambia de precio
    esc["es_base"] = esc["max_abs_delta"] <= TOL_CAMBIO
    esc = esc.drop(columns=["max_abs_delta"])

    # Valores base del grupo: se cuenta cada producto una sola vez
    prod_base = r.drop_duplicates(LLAVE_GRUPO + ["id_producto"])
    base_grupo = prod_base.groupby(LLAVE_GRUPO, sort=True).agg(
        R0_g=("ingreso_base", "sum"),
        V0_g=("volumen_base", "sum"),
        VS0_g=("value_share_base", "first"),
    ).reset_index()
    base_grupo["RM0_g"] = base_grupo["R0_g"] / base_grupo["VS0_g"]

    esc = esc.merge(base_grupo, on=LLAVE_GRUPO, how="left", validate="many_to_one")
    esc["RM"] = esc["R"] / esc["VS"]   # D4: RM_g,s = R_g,s / VS_g,s

    # Índice g de cada grupo (orden alfabético de la llave)
    orden_grupos = base_grupo[LLAVE_GRUPO].reset_index(drop=True)
    orden_grupos["g"] = np.arange(len(orden_grupos))
    esc = esc.merge(orden_grupos, on=LLAVE_GRUPO, how="left", validate="many_to_one")

    esc = esc.sort_values(["g", "escenario"]).reset_index(drop=True)
    columnas = ["g"] + LLAVE_ESCENARIO + ["n_productos", "es_base", "R", "V", "num",
                                           "VS", "RM", "R0_g", "V0_g", "VS0_g", "RM0_g"]
    return esc[columnas]


def valores_base(esc):
    """
    Indicadores de la situación base (precio_base y volumen_base).
    R0 = Σ R0_g ; V0 = Σ V0_g ; RM0 = Σ RM0_g ; VS0 = R0 / RM0 (decisión D4).
    Devuelve un diccionario con los cuatro valores.
    """
    grupos = esc.drop_duplicates("g")
    R0 = float(grupos["R0_g"].sum())
    V0 = float(grupos["V0_g"].sum())
    RM0 = float(grupos["RM0_g"].sum())
    return {"R0": R0, "V0": V0, "RM0": RM0, "VS0": R0 / RM0}


def main():
    resultados, resumen = leer_csv()
    validar(resultados, resumen)
    esc = construir_escenarios(resultados)

    # Comprobamos que salgan las cifras esperadas
    n_grupos = esc["g"].nunique()
    n_esc = len(esc)
    base = valores_base(esc)
    print(f"Grupos: {n_grupos} (esperado {ACEPTACION['grupos']})")
    print(f"Escenarios: {n_esc} (esperado {ACEPTACION['escenarios']})")
    print(f"R0  = {base['R0']:,.2f}  (esperado {ACEPTACION['R0']:,.2f})")
    print(f"V0  = {base['V0']:,.2f}  (esperado {ACEPTACION['V0']:,.2f})")
    print(f"VS0 = {base['VS0']:.5f}  (esperado {ACEPTACION['VS0']})")
    print(f"Escenarios base por grupo: min {esc.groupby('g')['es_base'].sum().min()}, "
          f"max {esc.groupby('g')['es_base'].sum().max()}")
    print(f"Escenarios con VS > 0: {(esc['VS'] > 0).all()}")

    cumple = (n_grupos == ACEPTACION["grupos"]
              and n_esc == ACEPTACION["escenarios"]
              and abs(base["R0"] - ACEPTACION["R0"]) < 0.01
              and abs(base["V0"] - ACEPTACION["V0"]) < 0.01
              and abs(base["VS0"] - ACEPTACION["VS0"]) < 5e-6)
    print("ACEPTACIÓN:", "CUMPLE" if cumple else "NO CUMPLE")

    RUTA_SALIDA.parent.mkdir(parents=True, exist_ok=True)
    esc.to_csv(RUTA_SALIDA, index=False)
    print(f"Guardado: {RUTA_SALIDA}")


if __name__ == "__main__":
    main()
