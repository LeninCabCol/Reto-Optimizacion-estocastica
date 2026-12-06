"""
Construye app/datos/datos.js con la tabla agregada por escenario y los resultados
precalculados del repositorio.

Lee únicamente:
  data/processed/escenarios_agregados.csv
  results/sa_calibracion_lambda.csv, cascada_exacta.csv, factibilidad_ventana.csv,
  wpi_extremos.csv, comparacion_metodos.csv
  app/datos/exacto_rejilla.csv (generado por app/tools/precalcular_exacto.py)

No lee data/raw/. El archivo generado se carga con <script>, así que funciona abriendo la página desde file://.

Ejecución (desde la raíz del repositorio):
  PYTHONDONTWRITEBYTECODE=1 python app/tools/construir_datos.py
"""

import json
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
PROCESADOS = RAIZ / "data" / "processed" / "escenarios_agregados.csv"
RESULTADOS = RAIZ / "results"
REJILLA = RAIZ / "app" / "datos" / "exacto_rejilla.csv"
SALIDA = RAIZ / "app" / "datos" / "datos.js"

# Cifras que debe reproducir la base (las mismas de src/data.py)
ACEPTACION = {"R0": 1490099691.33, "V0": 12700427.83, "VS0": 0.60212}


def ids_a_lista(cadena):
    return [int(x) for x in str(cadena).split(";")]


def redondear(x, n=12):
    return None if pd.isna(x) else round(float(x), n)


def construir_grupos(esc):
    """Una entrada por grupo, en el orden de la columna g."""
    grupos = []
    for g, df in esc.groupby("g", sort=True):
        df = df.sort_values("escenario")
        es_base = df["es_base"].astype(bool).tolist()
        base = es_base.index(True)  # primer escenario sin cambio de precio; de aquí arranca el recocido
        grupos.append({
            "g": int(g),
            "territorio": str(df["territorio"].iloc[0]),
            "categoria": str(df["categoria"].iloc[0]),
            "ids": df["escenario"].astype(int).tolist(),
            "R": [redondear(v) for v in df["R"]],
            "V": [redondear(v) for v in df["V"]],
            "num": [redondear(v) for v in df["num"]],
            "RM": [redondear(v) for v in df["RM"]],
            "es_base": es_base,
            "base": int(base),
            "R0_g": redondear(df["R0_g"].iloc[0]),
            "V0_g": redondear(df["V0_g"].iloc[0]),
        })
    return grupos


def sin_nan(obj):
    """Cambia los NaN por None (null en JSON), también dentro de listas y diccionarios."""
    if isinstance(obj, dict):
        return {k: sin_nan(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sin_nan(v) for v in obj]
    if isinstance(obj, float) and obj != obj:
        return None
    return obj


def main():
    esc = pd.read_csv(PROCESADOS)
    grupos = construir_grupos(esc)
    # RM0 sale de la columna RM0_g de la tabla (R0_g / VS0_g), igual que en src/data.py
    rm0 = esc.drop_duplicates("g").sort_values("g")["RM0_g"].sum()
    R0 = float(esc.drop_duplicates("g")["R0_g"].sum())
    V0 = float(esc.drop_duplicates("g")["V0_g"].sum())
    VS0 = R0 / float(rm0)
    if abs(R0 - ACEPTACION["R0"]) > 0.01 or abs(V0 - ACEPTACION["V0"]) > 0.01 \
            or abs(VS0 - ACEPTACION["VS0"]) > 5e-6:
        raise SystemExit(f"Base no reproduce la aceptación: R0={R0} V0={V0} VS0={VS0}")

    # λ con el mismo criterio de src/sa.py: primero la factibilidad y luego el error de VS
    cal = pd.read_csv(RESULTADOS / "sa_calibracion_lambda.csv")
    elegido = cal.sort_values(["tasa_factible", "error_abs_VS_medio"],
                              ascending=[False, True]).iloc[0]
    lam = {"multiplicador": float(elegido["multiplicador"]), "valor": float(elegido["lam"]),
           "tabla": cal.to_dict(orient="records")}

    # Cascada exacta, por (orden, θ, T)
    ce = pd.read_csv(RESULTADOS / "cascada_exacta.csv")
    exacta = []
    for r in ce.itertuples(index=False):
        exacta.append({
            "orden": r.orden, "theta_pct": float(r.theta_pct), "T": int(r.T_pp),
            "R": redondear(r.R_sobre_R0), "V": redondear(r.V_sobre_V0),
            "VS": redondear(r.VS), "WPI": redondear(r.WPI_pp),
            "cumple": bool(r.cumple_ventana), "ids": ids_a_lista(r.escenarios_ids),
            "tiempo_s": float(r.tiempo_s),
        })

    # Factibilidad (con T = 6 y 7, y las distancias de 7.5 y 8)
    fv = pd.read_csv(RESULTADOS / "factibilidad_ventana.csv")
    factibilidad = [{
        "T": float(r.T_pp), "factible": bool(r.factible), "WPI": redondear(r.WPI_obtenido),
        "R": redondear(r.R_sobre_R0), "V": redondear(r.V_sobre_V0), "VS": redondear(r.VS),
        "distancia": redondear(r.distancia_pp), "cumple": bool(r.cumple),
        "ids": ids_a_lista(r.escenarios_ids),
    } for r in fv.itertuples(index=False)]

    ext = pd.read_csv(RESULTADOS / "wpi_extremos.csv")
    fila_max = ext[ext["extremo"] == "max"].iloc[0]
    wpi_max = {"WPI": redondear(fila_max["WPI_pp"]), "ids": ids_a_lista(fila_max["escenarios_ids"])}

    comp = pd.read_csv(RESULTADOS / "comparacion_metodos.csv")
    comp = comp[~comp["metodo"].str.contains("genétic", case=False)]   # el genético no va en la interfaz
    comparacion = comp.where(pd.notna(comp), None).to_dict(orient="records")

    # Rejilla exacta: cascada MILP con θ = 10 % para T de 0.0 a 7.2 en pasos de 0.1, en los dos órdenes
    rej = pd.read_csv(REJILLA)
    rej_cols = ["orden", "decimas", "WPI", "R", "V", "VS", "estado", "ids"]
    rej_filas = []
    for r in rej.itertuples(index=False):
        ok = r.estado == "ok"
        rej_filas.append([
            r.orden, int(round(float(r.T) * 10)),
            redondear(r.WPI) if ok else None,
            redondear(r.R_sobre_R0) if ok else None,
            redondear(r.V_sobre_V0) if ok else None,
            redondear(r.VS) if ok else None,
            r.estado,
            ids_a_lista(r.escenarios_ids) if ok else None,
        ])

    datos = {
        "fuente": "data/processed/escenarios_agregados.csv y results/ (precalculados)",
        "base": {"R0": R0, "V0": V0, "RM0": float(rm0), "VS0": VS0},
        "lambda": lam,
        "grupos": grupos,
        "exacta": exacta,
        "rejilla": {"cols": rej_cols, "filas": rej_filas},
        "factibilidad": factibilidad,
        "wpi_max": wpi_max,
        "comparacion": comparacion,
        "theta_base": 10.0,
    }
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    datos = sin_nan(datos)
    cuerpo = json.dumps(datos, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    with open(SALIDA, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("/* Datos precalculados de la demostración. Generado por app/tools/construir_datos.py. */\n")
        fh.write("window.DATOS = " + cuerpo + ";\n")
    print(f"R0 = {R0:,.2f}; V0 = {V0:,.2f}; VS0 = {VS0:.5f}; grupos = {len(grupos)}")
    print(f"lambda = {lam['valor']!r} (multiplicador {lam['multiplicador']})")
    print(f"Rejilla exacta: {len(rej_filas)} filas")
    print(f"Guardado: {SALIDA} ({SALIDA.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
