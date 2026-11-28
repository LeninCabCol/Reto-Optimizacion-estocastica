"""
Evaluador de soluciones (Entregable 2, método jerárquico).

Una solución es un vector x = [e_1, …, e_G] con exactamente un escenario por grupo,
en el orden canónico de grupos (ver src/data.py). En este módulo cada e_g se representa
con la FILA de la tabla de escenarios (data/processed/escenarios_agregados.csv), así que
x es un arreglo de enteros de longitud G (o un lote de B soluciones, forma (B, G)).

Indicadores del portafolio (sumas sobre los grupos, complejidad O(G) por solución):
    R(x)   = Σ_g R_{g,e_g}
    V(x)   = Σ_g V_{g,e_g}
    VS(x)  = R(x) / Σ_g RM_{g,e_g}          (decisión D4)
    WPI(x) = 100 · Σ_g num_{g,e_g} / R(x)   (decisión D1b)

Además incluye un cálculo de REFERENCIA producto por producto (independiente de la
tabla agregada) para verificar el evaluador.

Ejecución: python src/evaluate.py   (corre la verificación con semilla fija)
"""

import numpy as np
import pandas as pd

from data import (LLAVE_GRUPO, construir_escenarios, leer_csv, valores_base,
                  validar)

# Semilla fija para la verificación (se registra aquí y en el reporte)
SEMILLA_VERIFICACION = 0
N_SOLUCIONES_VERIFICACION = 1000
TOL_VERIFICACION = 1e-9   # error relativo máximo aceptado


class Evaluador:
    """
    Evalúa soluciones de forma vectorizada a partir de la tabla de escenarios.
    """

    def __init__(self, esc):
        # Los arreglos siguen el orden de la tabla: primero por grupo g, luego por escenario.
        self.esc = esc.reset_index(drop=True)
        self.R = self.esc["R"].to_numpy(dtype=float)
        self.V = self.esc["V"].to_numpy(dtype=float)
        self.num = self.esc["num"].to_numpy(dtype=float)
        self.RM = self.esc["RM"].to_numpy(dtype=float)
        self.g = self.esc["g"].to_numpy(dtype=np.int64)
        self.G = int(self.g.max()) + 1

        # Filas de la tabla que pertenecen a cada grupo (para muestrear o validar)
        self.filas_por_grupo = [np.flatnonzero(self.g == k) for k in range(self.G)]

        base = valores_base(self.esc)
        self.R0 = base["R0"]
        self.V0 = base["V0"]
        self.VS0 = base["VS0"]

    # ------------------------------------------------------------------
    def fila(self, g, escenario_id):
        """Devuelve la fila de la tabla que corresponde al grupo g y al ID de escenario."""
        filas = self.filas_por_grupo[g]
        ids = self.esc["escenario"].to_numpy()[filas]
        pos = np.flatnonzero(ids == escenario_id)
        if len(pos) != 1:
            raise ValueError(f"Grupo {g} no tiene el escenario {escenario_id} (o está repetido).")
        return int(filas[pos[0]])

    def desde_ids(self, ids_por_grupo):
        """Convierte una lista de IDs de escenario (uno por grupo, orden canónico) en x."""
        return np.array([self.fila(g, e) for g, e in enumerate(ids_por_grupo)], dtype=np.int64)

    def a_ids(self, x):
        """Convierte x (filas de la tabla) en la lista de IDs de escenario por grupo."""
        return self.esc["escenario"].to_numpy()[np.asarray(x)].tolist()

    def validar_solucion(self, x):
        """Comprueba que x tenga exactamente un escenario por grupo, en el orden canónico."""
        x = np.asarray(x, dtype=np.int64)
        if x.ndim != 1 or len(x) != self.G:
            raise ValueError(f"x debe tener longitud {self.G}.")
        if not np.array_equal(self.g[x], np.arange(self.G)):
            raise ValueError("x no tiene un escenario por grupo en orden canónico.")
        return x

    # ------------------------------------------------------------------
    def evaluar(self, X):
        """
        X: arreglo (G,) o (B, G) con filas de la tabla.
        Devuelve un diccionario con arreglos de forma (B,) para R, V, VS y WPI
        (en puntos porcentuales, p. ej. 3.0 significa 3 %).
        """
        X = np.atleast_2d(np.asarray(X, dtype=np.int64))
        R = self.R[X].sum(axis=1)
        V = self.V[X].sum(axis=1)
        num = self.num[X].sum(axis=1)
        RM = self.RM[X].sum(axis=1)
        return {
            "R": R,
            "V": V,
            "VS": R / RM,
            "WPI": 100.0 * num / R,
        }

    def distancia_ventana(self, wpi, T):
        """
        d(x) = max(0, T − WPI, WPI − (T+1)) en puntos porcentuales (decisión D6).
        Es 0 si WPI está dentro de la ventana [T, T+1].
        """
        return np.maximum(0.0, np.maximum(T - wpi, wpi - (T + 1.0)))


# ----------------------------------------------------------------------
# Cálculo de REFERENCIA producto por producto (no usa la tabla agregada)
# ----------------------------------------------------------------------
def preparar_referencia(resultados):
    """Agrupa las filas crudas por (grupo, escenario) una sola vez, para acelerar la verificación."""
    return {llave: df for llave, df in resultados.groupby(
        LLAVE_GRUPO + ["escenario"], sort=True)}


def evaluar_producto_a_producto(ref, grupos_canonicos, ids_por_grupo):
    """
    ref: diccionario de preparar_referencia().
    grupos_canonicos: lista de tuplas (id_optimizacion, territorio, categoria) en orden canónico.
    ids_por_grupo: lista de IDs de escenario, uno por grupo.
    Recorre cada producto del escenario elegido y acumula sumas directamente de las filas crudas.
    """
    R = V = num = RM = 0.0
    for llave_grupo, esc_id in zip(grupos_canonicos, ids_por_grupo):
        filas = ref[llave_grupo + (esc_id,)]
        p = filas["precio_simulado"].to_numpy(dtype=float)
        p0 = filas["precio_base"].to_numpy(dtype=float)
        q = filas["volumen_opt"].to_numpy(dtype=float)
        delta = p / p0 - 1.0
        R_g = float(np.sum(p * q))
        V_g = float(np.sum(q))
        num_g = float(np.sum(delta * p * q))
        vs_g = float(filas["value_share_opt"].iloc[0])
        R += R_g
        V += V_g
        num += num_g
        RM += R_g / vs_g
    return {"R": R, "V": V, "VS": R / RM, "WPI": 100.0 * num / R}


def base_producto_a_producto(resultados):
    """Valores base R0, V0, VS0 con precio_base y volumen_base, producto por producto."""
    prod = resultados.drop_duplicates(LLAVE_GRUPO + ["id_producto"]).copy()
    prod["ing"] = prod["precio_base"] * prod["volumen_base"]
    R0 = float(prod["ing"].sum())
    V0 = float(prod["volumen_base"].sum())
    # RM0 = Σ_g R0_g / VS0_g (un VS base por grupo)
    por_grupo = prod.groupby(LLAVE_GRUPO, sort=True).agg(
        R0_g=("ing", "sum"), vs0=("value_share_base", "first")).reset_index()
    RM0 = float(np.sum(por_grupo["R0_g"] / por_grupo["vs0"]))
    return {"R0": R0, "V0": V0, "VS0": R0 / RM0}


# ----------------------------------------------------------------------
def verificar(esc, resultados, n=N_SOLUCIONES_VERIFICACION, semilla=SEMILLA_VERIFICACION):
    """
    Criterio de aceptación: el evaluador vectorizado coincide, con error
    relativo ≤ 1e-9, con el cálculo producto por producto en `n` soluciones aleatorias.
    El muestreo es uniforme e independiente por grupo (elección de diseño).
    """
    ev = Evaluador(esc)
    rng = np.random.default_rng(semilla)

    # Orden canónico de grupos (llave) y escenarios por grupo para la referencia
    grupos_canonicos = (esc.drop_duplicates("g").sort_values("g")[LLAVE_GRUPO]
                        .itertuples(index=False, name=None))
    grupos_canonicos = list(grupos_canonicos)
    ref = preparar_referencia(resultados)

    # Muestreo: una fila uniforme por grupo, repetido n veces
    X = np.empty((n, ev.G), dtype=np.int64)
    for k in range(ev.G):
        filas = ev.filas_por_grupo[k]
        X[:, k] = filas[rng.integers(0, len(filas), size=n)]

    vec = ev.evaluar(X)

    errores = {m: [] for m in ["R", "V", "VS", "WPI"]}
    for i in range(n):
        ids = ev.a_ids(X[i])
        ref_i = evaluar_producto_a_producto(ref, grupos_canonicos, ids)
        for m in errores:
            a = vec[m][i]
            b = ref_i[m]
            errores[m].append(abs(a - b) / max(abs(b), 1e-300))

    max_err = {m: float(np.max(v)) for m, v in errores.items()}
    return ev, max_err, all(v <= TOL_VERIFICACION for v in max_err.values())


def main():
    resultados, resumen = leer_csv()
    validar(resultados, resumen)
    esc = construir_escenarios(resultados)

    # Base: la versión agregada y la de producto por producto deben coincidir
    base_agg = valores_base(esc)
    base_ref = base_producto_a_producto(resultados)
    print("Base agregada  :", base_agg)
    print("Base producto  :", base_ref)

    ev, max_err, cumple = verificar(esc, resultados)
    print(f"Verificación con {N_SOLUCIONES_VERIFICACION} soluciones, semilla {SEMILLA_VERIFICACION}:")
    for m, e in max_err.items():
        print(f"  error relativo máximo en {m}: {e:.3e}")
    print("ACEPTACION (error relativo <= 1e-9):", "CUMPLE" if cumple else "NO CUMPLE")

    # Ejemplo de uso: evaluar la solución base (escenario base de cada grupo)
    base_ids = esc[esc["es_base"]].groupby("g")["escenario"].first().tolist()
    x_base = ev.desde_ids(base_ids)
    print("Solución con escenarios base (evaluador):", ev.evaluar(x_base))


if __name__ == "__main__":
    main()
