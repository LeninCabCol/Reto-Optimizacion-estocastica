"""
Línea base para detectar cambios: guarda la suma SHA-256 de los archivos ya validados del repositorio.

Uso:
  * `python src/linea_base.py guardar`  escribe results/exp_linea_base_hashes.csv con la
    suma SHA-256 de cada archivo de src/, results/ (sin los exp_*), data/processed/,
    docs/figuras/ (sin los exp_*) y requirements.txt.
  * `python src/linea_base.py comparar` compara el estado actual con ese archivo y lista
    los archivos que cambiaron, desaparecieron o son nuevos.

Sirve para comprobar que los experimentos nuevos no alteraron resultados que ya estaban validados.
"""

import hashlib
import sys

import pandas as pd

from data import RAIZ

RUTA_SALIDA = RAIZ / "results" / "exp_linea_base_hashes.csv"
CARPETAS = ["src", "results", "data/processed", "docs/figuras"]
EXTRA = ["requirements.txt"]


def suma(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def archivos():
    """Archivos ya validados: todos menos los que empiezan con exp_ y los __pycache__."""
    lista = []
    for carpeta in CARPETAS:
        for ruta in sorted((RAIZ / carpeta).rglob("*")):
            if not ruta.is_file() or "__pycache__" in ruta.parts:
                continue
            if ruta.name.startswith("exp_"):
                continue
            lista.append(ruta)
    lista += [RAIZ / e for e in EXTRA if (RAIZ / e).exists()]
    return lista


def estado():
    return {r.relative_to(RAIZ).as_posix(): suma(r) for r in archivos()}


def main():
    modo = sys.argv[1] if len(sys.argv) > 1 else "comparar"
    actual = estado()
    if modo == "guardar":
        if RUTA_SALIDA.exists():
            print("Ya existe la línea base; no se sobrescribe:", RUTA_SALIDA)
            return
        pd.DataFrame(sorted(actual.items()), columns=["archivo", "sha256"]).to_csv(
            RUTA_SALIDA, index=False)
        print(f"Línea base guardada ({len(actual)} archivos): {RUTA_SALIDA}")
        return
    base = dict(pd.read_csv(RUTA_SALIDA).values)
    cambiados = [a for a in base if a in actual and actual[a] != base[a]]
    faltan = [a for a in base if a not in actual]
    nuevos = [a for a in actual if a not in base]
    print(f"Archivos en la línea base: {len(base)}")
    print("Cambiados :", cambiados or "ninguno")
    print("Faltantes :", faltan or "ninguno")
    print("Nuevos    :", nuevos or "ninguno")


if __name__ == "__main__":
    main()
