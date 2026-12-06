"""
Genera app/assets/mapa_mexico.svg con los límites estatales y el contorno de la República
Mexicana, a partir de Natural Earth 10 m (dominio público).

El archivo de entrada viene del repositorio nvkelso/natural-earth-vector (commit
117488dc884bad03366ff727eca013e434615127, 2022-05-05):
  geojson/ne_10m_admin_1_states_provinces.geojson  (estados de México: features con adm0_a3 = MEX)
Licencia: dominio público (https://www.naturalearthdata.com/about/terms-of-use/).

Uso (desde la raíz del repositorio):
  PYTHONDONTWRITEBYTECODE=1 python app/tools/construir_mapa.py RUTA_ADMIN1_10M

El SVG tiene dos capas con exactamente las mismas coordenadas, para que no haya trazos dobles:
  1. La silueta del país: los mismos anillos rellenos y con trazo de 1.4 unidades. Solo se ve
     un halo de unas 0.7 unidades por fuera de la costa, que es el contorno del país.
  2. Los estados: relleno papel-2 y trazo de 0.6 unidades. Tapa la silueta y dibuja los
     límites estatales y la costa.
Islas: se descartan los anillos con área menor a AREA_MIN_GRADOS2 (grados²). Son muy
pequeñas y con trazo se ven como manchas oscuras. Se pierden Cozumel, Isla Mujeres, Isla de
Holbox, Islas Marías y parecidas; el contorno del continente y de Baja California se conserva.

Solo es el contorno como fondo de contexto; no ubica territorios.
"""

import json
import math
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
SALIDA = RAIZ / "app" / "assets" / "mapa_mexico.svg"

LON_MIN, LON_MAX = -118.6, -86.5
LAT_MIN, LAT_MAX = 14.4, 32.8
ESCALA_X = math.cos(math.radians(23.0))   # corrección de longitud a latitud media
TOLERANCIA_GRADOS = 0.008                 # ≈ 0.9 km
UNIDADES_POR_GRADO = 10                   # coordenadas enteras en décimas de grado
AREA_MIN_GRADOS2 = 0.05                   # los anillos más pequeños (islas) se descartan

GROSOR_PAIS = 1.4                         # unidades del viewBox (≈ 1.6 px a 331 px de ancho)
GROSOR_ESTADOS = 0.6                      # ≈ 0.7 px a 331 px de ancho

# Colores de la paleta de app/css/estilo.css
RELLENO_ESTADOS = "#e2e7e2"   # papel-2
TRAZO_ESTADOS = "#aebbb6"     # filo
TRAZO_PAIS = "#3c4e61"        # tinta-suave


def proyectar(lon, lat):
    return (lon - LON_MIN) * ESCALA_X, LAT_MAX - lat


def area_anillo(anillo):
    """Área en grados² con la fórmula de los zapatos (shoelace) sobre lon/lat."""
    a = 0.0
    for (x1, y1), (x2, y2) in zip(anillo, anillo[1:] + anillo[:1]):
        a += x1 * y2 - x2 * y1
    return abs(a) / 2.0


def distancia_al_segmento(p, a, b):
    (px, py), (ax, ay), (bx, by) = p, a, b
    dx, dy = bx - ax, by - ay
    if dx == 0 and dy == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def rdp(puntos, tol):
    """Ramer-Douglas-Peucker, iterativo. Conserva los extremos."""
    if len(puntos) < 3:
        return puntos
    keep = [False] * len(puntos)
    keep[0] = keep[-1] = True
    pila = [(0, len(puntos) - 1)]
    while pila:
        i, j = pila.pop()
        dmax, idx = 0.0, None
        for k in range(i + 1, j):
            d = distancia_al_segmento(puntos[k], puntos[i], puntos[j])
            if d > dmax:
                dmax, idx = d, k
        if idx is not None and dmax > tol:
            keep[idx] = True
            pila.append((i, idx))
            pila.append((idx, j))
    return [p for p, k in zip(puntos, keep) if k]


def anillo_a_path(anillo):
    proy = [proyectar(lon, lat) for lon, lat in anillo]
    simple = rdp(proy, TOLERANCIA_GRADOS)
    enteros = [(round(x * UNIDADES_POR_GRADO), round(y * UNIDADES_POR_GRADO)) for x, y in simple]
    limpios = [enteros[0]]
    for p in enteros[1:]:
        if p != limpios[-1]:
            limpios.append(p)
    if len(limpios) < 3:
        return ""
    partes = [f"M{limpios[0][0]} {limpios[0][1]}"]
    partes += [f"L{x} {y}" for x, y in limpios[1:]]
    return "".join(partes) + "Z"


def poligonos_de(geom):
    if geom["type"] == "Polygon":
        return [geom["coordinates"]]
    if geom["type"] == "MultiPolygon":
        return geom["coordinates"]
    raise SystemExit(f"Geometría no esperada: {geom['type']}")


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Uso: python app/tools/construir_mapa.py RUTA_ADMIN1_10M")
    datos = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    mex = [f for f in datos["features"] if f["properties"].get("adm0_a3") == "MEX"]
    if len(mex) < 30:
        raise SystemExit(f"Se esperaban los estados de México, hay {len(mex)}")

    trazos = []
    descartados = 0
    for f in mex:
        for poligono in poligonos_de(f["geometry"]):
            for anillo in poligono:
                if area_anillo(anillo) < AREA_MIN_GRADOS2:
                    descartados += 1
                    continue
                d = anillo_a_path(anillo)
                if d:
                    trazos.append(d)
    d_total = "".join(trazos)

    ancho = round((LON_MAX - LON_MIN) * ESCALA_X * UNIDADES_POR_GRADO)
    alto = round((LAT_MAX - LAT_MIN) * UNIDADES_POR_GRADO)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {ancho} {alto}" role="img" '
        'aria-label="Mapa de contexto de la República Mexicana con límites estatales">'
        '<desc>Límites estatales y contorno de México, Natural Earth 10 m, dominio público. '
        'Solo fondo de contexto; no ubica territorios.</desc>'
        f'<path fill="{TRAZO_PAIS}" stroke="{TRAZO_PAIS}" stroke-width="{GROSOR_PAIS}" '
        f'stroke-linejoin="round" fill-rule="evenodd" d="{d_total}"/>'
        f'<path fill="{RELLENO_ESTADOS}" stroke="{TRAZO_ESTADOS}" stroke-width="{GROSOR_ESTADOS}" '
        f'stroke-linejoin="round" fill-rule="evenodd" d="{d_total}"/>'
        "</svg>\n"
    )
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    SALIDA.write_text(svg, encoding="utf-8")
    print(f"Guardado: {SALIDA} ({len(svg.encode('utf-8'))} bytes; "
          f"{len(trazos)} anillos dibujados, {descartados} islas descartadas)")


if __name__ == "__main__":
    main()
