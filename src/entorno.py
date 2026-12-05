"""
Registro del equipo de cómputo y del software con el que se corren los experimentos.

Qué hace: consulta (solo lectura) el modelo del equipo, procesador, memoria, discos,
sistema operativo, plan de energía y las versiones de Python y de las bibliotecas, y lo
guarda en results/exp_entorno.csv (sección, clave, valor, fuente).

Lo que NO se puede comprobar desde aquí queda marcado "no verificado" (por ejemplo, la
frecuencia máxima en turbo y si HiGHS usa varios hilos): no se escribe un dato inventado.

Ejecución: python src/entorno.py
"""

import json
import platform
import subprocess
import sys
from importlib import metadata

import pandas as pd

from data import RAIZ

RUTA_SALIDA = RAIZ / "results" / "exp_entorno.csv"
URL_APP = "https://ensamble-precios.vercel.app/"
URL_REPO = "https://github.com/LeninCabCol/Reto-Optimizacion-estocastica"


def powershell(comando):
    """Ejecuta una consulta de PowerShell y devuelve su salida (texto) o None si falla."""
    try:
        prefijo = "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
        r = subprocess.run(["powershell", "-NoProfile", "-Command", prefijo + comando],
                           capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=60)
        return (r.stdout or "").strip() if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def cim(clase, propiedades):
    """Instancias de una clase CIM como lista de diccionarios."""
    salida = powershell(f"Get-CimInstance {clase} | Select-Object {','.join(propiedades)} "
                        f"| ConvertTo-Json -Compress")
    if not salida:
        return []
    datos = json.loads(salida)
    return datos if isinstance(datos, list) else [datos]


def version(paquete):
    try:
        return metadata.version(paquete)
    except metadata.PackageNotFoundError:
        return "no instalado"


def main():
    filas = []

    def anotar(seccion, clave, valor, fuente):
        filas.append({"seccion": seccion, "clave": clave, "valor": valor, "fuente": fuente})

    # ---- Equipo ----
    for c in cim("Win32_ComputerSystem", ["Manufacturer", "Model", "TotalPhysicalMemory"]):
        anotar("hardware", "fabricante", c["Manufacturer"], "Win32_ComputerSystem")
        anotar("hardware", "modelo", c["Model"], "Win32_ComputerSystem")
        gb = int(c["TotalPhysicalMemory"]) / 1024 ** 3
        anotar("hardware", "ram_bytes", int(c["TotalPhysicalMemory"]), "Win32_ComputerSystem")
        anotar("hardware", "ram_gib", round(gb, 2), "Win32_ComputerSystem (bytes / 1024^3)")
    for i, c in enumerate(cim("Win32_Processor", [
            "Name", "NumberOfCores", "NumberOfLogicalProcessors", "MaxClockSpeed"])):
        anotar("hardware", f"procesador_{i}", c["Name"], "Win32_Processor")
        anotar("hardware", f"nucleos_fisicos_{i}", c["NumberOfCores"], "Win32_Processor")
        anotar("hardware", f"procesadores_logicos_{i}", c["NumberOfLogicalProcessors"],
               "Win32_Processor")
        anotar("hardware", f"frecuencia_reportada_mhz_{i}", c["MaxClockSpeed"],
               "Win32_Processor.MaxClockSpeed (frecuencia reportada por Windows)")
    anotar("hardware", "frecuencia_maxima_turbo", "no verificado",
           "no está disponible en Windows; requeriría la ficha oficial del fabricante")
    discos = [d for d in cim("Win32_DiskDrive", ["Model", "Size"]) if d.get("Size")]
    for i, d in enumerate(discos):   # se omiten unidades sin medio (tamaño vacío)
        anotar("hardware", f"disco_{i}_modelo", d["Model"], "Win32_DiskDrive")
        anotar("hardware", f"disco_{i}_tamano_gb_decimal", round(int(d["Size"]) / 1e9, 1),
               "Win32_DiskDrive.Size / 1e9")

    # ---- Sistema operativo y energía ----
    for c in cim("Win32_OperatingSystem", ["Caption", "Version", "OSArchitecture"]):
        anotar("sistema", "sistema_operativo", c["Caption"], "Win32_OperatingSystem")
        anotar("sistema", "version_so", c["Version"], "Win32_OperatingSystem")
        anotar("sistema", "arquitectura", c["OSArchitecture"], "Win32_OperatingSystem")
    esquema = powershell("powercfg /getactivescheme")
    anotar("sistema", "plan_de_energia_al_registrar", esquema or "no disponible",
           "powercfg /getactivescheme (se registra al momento de correr este script)")

    # ---- Software ----
    anotar("software", "python", sys.version.split()[0], "sys.version")
    anotar("software", "implementacion_python", platform.python_implementation(), "platform")
    for p in ["numpy", "pandas", "scipy", "matplotlib"]:
        anotar("software", p, version(p), "importlib.metadata")
    for p in ["ipykernel", "nbformat", "nbconvert", "nbclient"]:
        anotar("software", p, version(p), "importlib.metadata (solo para el notebook)")
    node = powershell("node --version")
    anotar("software", "node_js", node or "no disponible",
           "node --version (solo se usa en las pruebas de la aplicación)")
    anotar("software", "solver_milp", f"HiGHS vía scipy.optimize.milp (scipy {version('scipy')})",
           "src/exacto.py")
    anotar("software", "aplicacion_web", URL_APP, "dato del equipo")
    anotar("software", "repositorio", URL_REPO, "dato del equipo")

    # ---- Procesos por experimento ----
    anotar("procesos", "recocido_simulado", "1 proceso de Python, secuencial", "src/sa.py")
    anotar("procesos", "algoritmo_genetico", "1 proceso de Python, secuencial", "src/ga.py")
    anotar("procesos", "milp",
           "HiGHS con la configuración por defecto de SciPy; si usa varios hilos internos: "
           "no verificado", "src/exacto.py")
    anotar("procesos", "rejilla_exacta_de_la_aplicacion",
           "6 procesos en paralelo (los tiempos de esa rejilla no se usan como tiempos del "
           "experimento)", "app/README.md")
    anotar("procesos", "experimentos_con_tiempos_citados",
           "un proceso a la vez, secuencial, en esta misma computadora", "protocolo de medición")

    tabla = pd.DataFrame(filas)
    RUTA_SALIDA.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(RUTA_SALIDA, index=False)
    print(tabla.to_string(index=False))
    print(f"\nGuardado en: {RUTA_SALIDA}")


if __name__ == "__main__":
    main()
