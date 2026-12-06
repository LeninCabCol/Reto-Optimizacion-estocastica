# Recomendación de precios a nivel portafolio (Arca Continental)

Proyecto de Optimización Estocástica (Tec de Monterrey, Equipo 2). La herramienta de Pricing de Arca Continental ya generó, para cada grupo territorio–categoría, un conjunto de escenarios de precio. Aquí se elige un escenario por grupo, ni más ni menos, de modo que todo el portafolio cumpla un incremento de precio ponderado (WPI) objetivo y salga lo mejor posible en Revenue, Volume y Value Share.

- **Cómo se decide:** una cascada jerárquica, sin ponderaciones. Primero se maximiza Revenue. Luego se maximiza Volume entre las soluciones que pierden, como mucho, θ = 10 % de la distancia al óptimo de Revenue. Al final se maximiza Value Share con esos dos pisos. La ventana del WPI es [T, T+1].
- **Método propuesto:** recocido simulado por etapas, con evaluación incremental y penalización continua cuando el WPI se sale de la ventana.
- **Con qué se compara:** el modelo exacto (programación lineal entera mixta con HiGHS, a través de `scipy.optimize.milp`) y un algoritmo genético con penalización binaria, que es la solución base de la guía del reto.
- **Incertidumbre:** simulación de Monte Carlo con ruido normal en el volumen de cada producto. La desviación (σ) y la correlación (ρ) del ruido son supuestos del equipo; no se estimaron con los datos.
- **Aplicación web:** https://ensamble-precios.vercel.app/ (el código está en `app/`).
- **Repositorio:** https://github.com/LeninCabCol/Reto-Optimizacion-estocastica

## Datos confidenciales

Los dos CSV originales del socio formador (`Resultados de Optimizacion.csv` y `Resumen de Escenarios.csv`) no están en el repositorio y no deben subirse. Hay que dejarlos en `data/raw/`, que `.gitignore` excluye. Lo que sí se incluye es la tabla agregada por escenario, `data/processed/escenarios_agregados.csv`, y lo que hay en `results/`.

Sin los CSV originales se pueden leer los resultados de `results/`, ver las figuras de `docs/figuras/` y usar la aplicación de `app/`. Los scripts que reconstruyen los datos sí los necesitan: `data.py`, `exacto*.py`, `sa*.py`, `ga*.py`, `montecarlo*.py`, `solucion_final.py`, `verificar_experimentos.py`, `escalabilidad.py`, `curva_wpi.py` y el cuaderno.

## Estructura

```
app/                 aplicación web (sitio estático en HTML, CSS y JavaScript; ver app/README.md)
data/raw/            CSV originales (no se suben)
data/processed/      escenarios_agregados.csv (una fila por escenario)
docs/                figuras, modelo matemático (docs/entregable2/) y referencias
notebooks/           cuaderno reproducible, de los datos a la recomendación
results/             todos los resultados (qué script produce cada archivo: results/README.md)
src/                 código del proyecto
requirements.txt     versiones con las que se verificó el proyecto
```

## Código (`src/`)

| Script | Qué hace |
|---|---|
| `data.py` | Lee, valida y agrega los datos; escribe `data/processed/escenarios_agregados.csv`. |
| `evaluate.py` | Evalúa un portafolio: R, V, Value Share y WPI de un vector de escenarios. |
| `factibilidad.py` | WPI máximo y mínimo alcanzables, y factibilidad para cada WPI objetivo. |
| `exacto.py`, `exacto_registro.py` | Cascada exacta con MILP. El segundo registra cada MILP (estado, tiempo, brecha). |
| `sa.py`, `sa_registro.py`, `sa_convergencia.py` | Recocido simulado por etapas, las corridas con 30 semillas y la trayectoria de convergencia. |
| `ga.py`, `ga_registro.py` | Algoritmo genético base. |
| `muestreo.py`, `curva_wpi.py` | Muestreo de portafolios uniformes y curva del WPI frente al objetivo. |
| `montecarlo.py`, `margen_seguridad.py`, `montecarlo_1000.py` | Ruido en el volumen, margen de seguridad y Monte Carlo con 1,000 simulaciones. |
| `escala.py`, `escalabilidad.py`, `instancias.py` | Instancias reales y sintéticas, y pruebas de escalabilidad. |
| `comparacion_final.py`, `solucion_final.py`, `figuras_experimentos.py` | Tablas de comparación, solución final y figuras. |
| `entorno.py`, `linea_base.py`, `verificar_*.py` | Registro del equipo de cómputo, huellas para detectar cambios y verificaciones. |

## Cómo correrlo

Los experimentos se corrieron con Python 3.11. Desde la carpeta del repo:

```bash
python -m pip install -r requirements.txt
PYTHONDONTWRITEBYTECODE=1 python src/exacto_registro.py       # cascada exacta registrada (≈ 2 min)
PYTHONDONTWRITEBYTECODE=1 python src/sa_registro.py           # recocido, 660 corridas (≈ 6 min)
```

El orden completo de los experimentos, lo que tardó cada uno y las semillas están en `results/README.md` y en `results/exp_semillas.csv`. Los scripts que miden tiempos hay que correrlos de uno en uno.

El cuaderno se ejecuta desde la carpeta `notebooks/`:

```bash
python -m jupyter nbconvert --to notebook --execute --inplace experimentos_ensamble_precios.ipynb
```

Con `RECALCULAR_PESADO = False` (el valor por omisión) el cuaderno recalcula en vivo una cascada exacta, 30 corridas del recocido y 1,000 simulaciones de Monte Carlo, y lee de `results/` lo que tarda más. En la computadora del equipo toma unos 35 s.

## Verificación

`python src/verificar_experimentos.py` vuelve a calcular las cifras por otro camino (por ejemplo, los indicadores producto por producto desde el CSV original) y escribe `results/exp_verificacion.csv` y `results/exp_trazabilidad.csv`.

## Equipo de cómputo

Todos los tiempos se midieron en una laptop Dell G15 5530 (Intel Core i7-13650HX, 32 GB de RAM, Windows 11). El detalle está en `results/exp_entorno.csv`.
