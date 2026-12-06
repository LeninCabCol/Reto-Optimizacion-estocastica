"""
Cascada completa del MILP para la instancia I3 (réplica sintética 100×) y su fila en exp_escalabilidad.csv.

Hay que correrlo después de src/escalabilidad.py, porque ese script reescribe
results/exp_escalabilidad.csv desde cero y no incluye esta fila. Aquí se mide el tiempo de la
cascada completa (tres niveles, orden R>V>VS, el WPI objetivo T de exp_instancias.csv y un
límite de 600 s por MILP). Por eso conviene correrlo solo, sin otros procesos pesados en la
computadora; tarda unos 25 minutos.

Agrega una fila con instancia I3 y MILP_modo "cascada completa (límite por nivel 600 s)". Si ya
existe, la reemplaza, así que se puede repetir sin duplicar nada. Las demás filas no cambian,
incluida la de nivel 1 de I3 que genera escalabilidad.py.

Uso:
  python src/escalabilidad_i3.py
      Corre la cascada en esta computadora y fusiona el resultado en results/exp_escalabilidad.csv.
  python src/escalabilidad_i3.py --desde-json ruta
      Fusiona una cascada ya calculada (JSON escrito con --guardar-json) sin volver a resolver.
  Opciones: --csv ruta (CSV a modificar; por omisión results/exp_escalabilidad.csv),
            --guardar-json ruta (guarda la cascada calculada en un JSON).

Ejecución: PYTHONDONTWRITEBYTECODE=1 python src/escalabilidad_i3.py
"""

import argparse
import csv
import io
import json
import time

import pandas as pd

import escalabilidad as E
import exacto
import exacto_registro
from data import RAIZ, construir_escenarios, leer_csv, validar
from evaluate import Evaluador

RUTA_RESULTADOS = RAIZ / "results"
MODO = "cascada completa (límite por nivel 600 s)"
LIMITE_NIVEL_S = float(exacto.TIEMPO_LIMITE)      # límite de cada MILP dentro de cascada_registrada
COLUMNAS_NUEVAS = ["MILP_llego_al_limite", "MILP_niveles_status_highs", "MILP_niveles_estado",
                   "MILP_niveles_tiempo_s", "MILP_niveles_brecha_mip"]
TOLERANCIA_NIVEL1 = 1e-7


def calcular_cascada():
    """Corre la cascada completa de I3 (misma instancia, orden y T que escalabilidad.py) y devuelve un diccionario."""
    resultados, resumen = leer_csv()
    validar(resultados, resumen)
    esc = construir_escenarios(resultados)
    inst = pd.read_csv(RUTA_RESULTADOS / "exp_instancias.csv").set_index("instancia")
    T = int(inst.loc["I3", "T_experimento"])
    ev = Evaluador(E.construir("I3", esc))
    print(f"I3: grupos {ev.G}, escenarios {len(ev.R)}, T = {T} pp", flush=True)
    filas = []
    res, motivo, t_total = exacto_registro.cascada_registrada(ev, T, E.ORDEN, filas)
    salida = {"instancia": "I3", "T": T, "t_total_s": t_total, "motivo": motivo, "ok": res is not None,
              "filas": filas, "R0": float(ev.R0), "V0": float(ev.V0), "grupos": int(ev.G),
              "escenarios": int(len(ev.R))}
    if res is not None:
        x, _ = res
        v = ev.evaluar(x)
        salida.update({"R_sobre_R0": float(v["R"][0] / ev.R0), "V_sobre_V0": float(v["V"][0] / ev.V0),
                       "VS": float(v["VS"][0]), "WPI_pp": float(v["WPI"][0]),
                       "escenarios_ids": ";".join(str(int(e)) for e in x)})
    print(f"cascada: ok={salida['ok']} tiempo total {t_total:.3f} s {motivo}", flush=True)
    return salida


def fila_cascada(salida, base):
    """Arma la fila de la cascada completa; `base` es la fila de nivel 1 de I3 que ya está en el CSV."""
    f = salida["filas"]
    R0 = salida["R0"]
    nivel1 = f[0]["valor_nivel"] / R0
    if abs(nivel1 - float(base["MILP_R_nivel1_sobre_R0"])) > TOLERANCIA_NIVEL1:
        raise SystemExit(f"el nivel 1 de la cascada ({nivel1!r}) no coincide con la fila de nivel 1 "
                         f"({base['MILP_R_nivel1_sobre_R0']}); no se modifica el CSV")

    def txt(x):
        return "" if x is None else repr(x)

    return {"instancia": "I3", "tipo": base["tipo"], "sintetica": "True", "grupos": base["grupos"],
            "escenarios": base["escenarios"], "T_pp": base["T_pp"], "MILP_modo": MODO,
            "MILP_limite_s": repr(LIMITE_NIVEL_S), "MILP_tiempo_total_s": repr(salida["t_total_s"]),
            "MILP_tiempo_nivel1_s": repr(f[0]["tiempo_s"]), "MILP_milps": str(len(f)),
            "MILP_estado": ";".join(sorted({x["estado"] for x in f})),
            "MILP_brecha_max": repr(max((x["brecha_mip"] or 0.0) for x in f)),
            "MILP_R_nivel1_sobre_R0": repr(nivel1),
            "MILP_R_sobre_R0": repr(salida["R_sobre_R0"]), "MILP_V_sobre_V0": repr(salida["V_sobre_V0"]),
            "MILP_VS": repr(salida["VS"]), "MILP_WPI_pp": repr(salida["WPI_pp"]),
            "MILP_status_highs": "",
            "MILP_llego_al_limite": str(any(x["status_highs"] == 1 for x in f)),
            "MILP_niveles_status_highs": ";".join(str(x["status_highs"]) for x in f),
            "MILP_niveles_estado": ";".join(f"{x['nivel']}:{x['estado']}" for x in f),
            "MILP_niveles_tiempo_s": ";".join(repr(x["tiempo_s"]) for x in f),
            "MILP_niveles_brecha_mip": ";".join(txt(x["brecha_mip"]) for x in f)}


def fusionar(salida, ruta_csv):
    """Agrega o reemplaza en el CSV la fila de la cascada completa de I3. Las demás no cambian."""
    if not salida["ok"]:
        raise SystemExit(f"la cascada no concluyó ({salida['motivo']}); no se modifica {ruta_csv}")
    with open(ruta_csv, newline="", encoding="utf-8") as fh:
        raw = fh.read()
    fin = "\r\n" if "\r\n" in raw else "\n"
    filas = list(csv.reader(io.StringIO(raw)))
    original = filas[0]
    registros = [dict(zip(original, r)) for r in filas[1:]]
    cab = original + [c for c in COLUMNAS_NUEVAS if c not in original]
    niveles1 = [r for r in registros if r["instancia"] == "I3" and r["MILP_modo"].startswith("solo nivel 1")]
    if len(niveles1) != 1:
        raise SystemExit(f"se esperaba una fila de nivel 1 de I3 y hay {len(niveles1)}; no se modifica el CSV")
    nueva = fila_cascada(salida, niveles1[0])
    existentes = [i for i, r in enumerate(registros) if r["instancia"] == "I3" and r["MILP_modo"] == MODO]
    if existentes:
        registros[existentes[0]] = {**registros[existentes[0]], **nueva}
        accion = "reemplazada"
    else:
        registros.append(nueva)
        accion = "agregada"
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator=fin)
    w.writerow(cab)
    for r in registros:
        w.writerow([r.get(c, "") for c in cab])
    with open(ruta_csv, "w", newline="", encoding="utf-8") as fh:
        fh.write(buf.getvalue())
    print(f"fila de cascada completa de I3 {accion} en {ruta_csv} (filas de datos: {len(registros)})", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Cascada completa de I3 y su fila en exp_escalabilidad.csv.")
    ap.add_argument("--desde-json", help="usar una cascada ya calculada (JSON) en vez de resolver")
    ap.add_argument("--csv", default=str(RUTA_RESULTADOS / "exp_escalabilidad.csv"),
                    help="CSV a modificar (por omisión, results/exp_escalabilidad.csv)")
    ap.add_argument("--guardar-json", help="guardar la cascada calculada en este JSON")
    args = ap.parse_args()
    if args.desde_json:
        with open(args.desde_json, encoding="utf-8") as fh:
            salida = json.load(fh)
        print(f"cascada leída de {args.desde_json}", flush=True)
    else:
        t0 = time.time()
        salida = calcular_cascada()
        print(f"tiempo de pared: {time.time() - t0:.1f} s", flush=True)
    if args.guardar_json:
        with open(args.guardar_json, "w", encoding="utf-8") as fh:
            json.dump(salida, fh, ensure_ascii=False, indent=1, default=str)
    fusionar(salida, args.csv)


if __name__ == "__main__":
    main()
