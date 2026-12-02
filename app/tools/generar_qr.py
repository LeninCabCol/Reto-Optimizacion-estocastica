"""
Genera app/assets/qr.svg con el enlace público de la demostración.

Requiere la biblioteca segno (pip install segno).

Uso (desde la raíz del repositorio):
  PYTHONDONTWRITEBYTECODE=1 python app/tools/generar_qr.py https://EJEMPLO.vercel.app
"""

import sys
from pathlib import Path

import segno

RAIZ = Path(__file__).resolve().parents[2]
SALIDA = RAIZ / "app" / "assets" / "qr.svg"


def main():
    if len(sys.argv) != 2 or not sys.argv[1].startswith(("http://", "https://")):
        raise SystemExit("Uso: python app/tools/generar_qr.py URL_PUBLICA")
    url = sys.argv[1]
    qr = segno.make(url, error="m")
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    qr.save(SALIDA, scale=8, border=2, dark="#10233A", light=None)
    print(f"QR de {url} guardado en {SALIDA}")


if __name__ == "__main__":
    main()
