"""
Calcula la cascada jerárquica exacta (MILP, θ = 10 %) en una rejilla de WPI objetivo,
T = 0.0, 0.1, ..., 7.2, y con los dos órdenes de prioridad (R>V>VS y V>R>VS).

Usa la función `cascada` de src/exacto.py tal cual y la misma tabla agregada por escenario
(data/processed/escenarios_agregados.csv) que usa la aplicación. No lee data/raw/ ni
escribe en src/ ni en results/.

Salida: app/datos/exacto_rejilla.csv (una fila por orden y T).
Avance: app/datos/exacto_rejilla_parcial.jsonl, que se borra al terminar. Si el proceso se
interrumpe, al volver a correrlo sigue con las cascadas que faltan.

Validación: con T de 0 a 5 y θ = 10 % compara contra results/cascada_exacta.csv y al final
reporta el error relativo máximo.

Ejecución (desde la raíz del repositorio):
  PYTHONDONTWRITEBYTECODE=1 python app/tools/precalcular_exacto.py
"""

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))

import pandas as pd  # noqa: E402

PROCESADOS = RAIZ / "data" / "processed" / "escenarios_agregados.csv"
REFERENCIA = RAIZ / "results" / "cascada_exacta.csv"
DATOS = RAIZ / "app" / "datos"
SALIDA = DATOS / "exacto_rejilla.csv"
PARCIAL = DATOS / "exacto_rejilla_parcial.jsonl"

THETA = 0.10
ORDENES = [("R", "V", "VS"), ("V", "R", "VS")]
REJILLA = [round(k / 10, 1) for k in range(73)]   # 0.0 … 7.2 sin error de coma flotante
PROCESOS = 6
COLUMNAS = ["orden", "T", "WPI", "R_sobre_R0", "V_sobre_V0", "VS", "tiempo_s",
            "escenarios_ids", "estado"]

_ev = None


def _iniciar_trabajador():
    """Carga la tabla de escenarios una sola vez en cada proceso."""
    global _ev
    sys.dont_write_bytecode = True
    from evaluate import Evaluador
    _ev = Evaluador(pd.read_csv(PROCESADOS))


def _tarea(par):
    """Corre la cascada exacta de un (orden, T) y devuelve una fila."""
    import exacto
    orden, T = par
    etiqueta = ">".join(orden)
    t0 = time.time()
    try:
        r = exacto.cascada(_ev, T, orden, THETA, {})
        estado = "ok" if (r["cumple_ventana"] and r["cumple_a_tol"] and r["cumple_b_tol"]) \
            else "fuera de umbral"
        fila = {"orden": etiqueta, "T": T, "WPI": r["WPI_pp"], "R_sobre_R0": r["R_sobre_R0"],
                "V_sobre_V0": r["V_sobre_V0"], "VS": r["VS"],
                "tiempo_s": round(time.time() - t0, 2), "escenarios_ids": r["escenarios_ids"],
                "estado": estado}
    except RuntimeError as exc:
        mensaje = str(exc)
        estado = "sin solución" if "infactible" in mensaje else f"error: {mensaje}"
        fila = {"orden": etiqueta, "T": T, "WPI": None, "R_sobre_R0": None, "V_sobre_V0": None,
                "VS": None, "tiempo_s": round(time.time() - t0, 2), "escenarios_ids": "",
                "estado": estado}
    return fila


def _clave(orden, T):
    etiqueta = ">".join(orden) if isinstance(orden, tuple) else orden
    return (etiqueta, round(float(T), 1))


def _leer_parcial():
    hechos = {}
    if PARCIAL.exists():
        for linea in PARCIAL.read_text(encoding="utf-8").splitlines():
            if linea.strip():
                fila = json.loads(linea)
                hechos[_clave(fila["orden"], fila["T"])] = fila
    return hechos


def _validar(tabla):
    """Compara T = 0…5 (θ = 10 %) con results/cascada_exacta.csv."""
    ref = pd.read_csv(REFERENCIA)
    ref = ref[(ref["theta_pct"] == 10.0) & (ref["T_pp"].between(0, 5))]
    maximo = 0.0
    ids_ok = True
    nombres = {"R_sobre_R0": "R_sobre_R0", "V_sobre_V0": "V_sobre_V0", "VS": "VS", "WPI": "WPI_pp"}
    for r in ref.itertuples(index=False):
        fila = tabla[(tabla["orden"] == r.orden) & (tabla["T"].round(1) == float(r.T_pp))]
        if len(fila) != 1:
            raise SystemExit(f"Falta la fila {r.orden} T={r.T_pp} en la rejilla")
        fila = fila.iloc[0]
        for col_nueva, col_ref in nombres.items():
            ref_v = float(getattr(r, col_ref))
            nuevo = float(fila[col_nueva])
            error = abs(nuevo - ref_v) / max(abs(ref_v), 1e-300)
            maximo = max(maximo, error)
        if str(fila["escenarios_ids"]) != str(r.escenarios_ids):
            ids_ok = False
            print(f"  Escenarios distintos en {r.orden} T={r.T_pp}")
    print(f"Validación contra results/cascada_exacta.csv (θ = 10 %, T = 0…5, {len(ref)} filas):")
    print(f"  error relativo máximo = {maximo:.3e} (criterio ≤ 1e-9)")
    print(f"  escenarios idénticos = {ids_ok}")
    return maximo, ids_ok


def main():
    DATOS.mkdir(parents=True, exist_ok=True)
    tareas = [(orden, T) for orden in ORDENES for T in REJILLA]
    hechos = _leer_parcial()
    pendientes = [t for t in tareas if _clave(t[0], t[1]) not in hechos]
    print(f"Rejilla: {len(tareas)} cascadas ({len(hechos)} ya calculadas, "
          f"{len(pendientes)} pendientes) con {PROCESOS} procesos.", flush=True)

    t_inicio = time.time()
    total = len(pendientes)
    if pendientes:
        with mp.Pool(PROCESOS, initializer=_iniciar_trabajador) as pool, \
                open(PARCIAL, "a", encoding="utf-8") as fh:
            for i, fila in enumerate(pool.imap_unordered(_tarea, pendientes), 1):
                fh.write(json.dumps(fila, ensure_ascii=False) + "\n")
                fh.flush()
                hechos[_clave(fila["orden"], fila["T"])] = fila
                print(f"[{i}/{total}] {fila['orden']:>7} T={fila['T']:.1f} "
                      f"estado={fila['estado']} tiempo={fila['tiempo_s']} s "
                      f"transcurrido={time.time() - t_inicio:.0f} s", flush=True)
    duracion = time.time() - t_inicio

    filas = []
    for orden in ORDENES:
        for T in REJILLA:
            filas.append(hechos[_clave(orden, T)])
    tabla = pd.DataFrame(filas, columns=COLUMNAS)
    tabla.to_csv(SALIDA, index=False)
    print(f"Guardado: {SALIDA} ({len(tabla)} filas)")
    print(f"Tiempo de cómputo de esta corrida: {duracion:.1f} s "
          f"({duracion / 60:.1f} min) con {PROCESOS} procesos")
    print("Estados:", tabla["estado"].value_counts().to_dict())
    tabla_val = tabla.assign(T=tabla["T"].astype(float))
    _validar(tabla_val)
    PARCIAL.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
