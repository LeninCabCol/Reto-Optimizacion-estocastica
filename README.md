# Recomendación de precios a nivel portafolio (Arca Continental)

Proyecto de la materia Optimización Estocástica (Tec de Monterrey, Equipo 2). A partir de las alternativas de precio que ya generó la herramienta de Pricing de Arca Continental (un conjunto de escenarios por cada grupo territorio–categoría), se elige **exactamente un escenario por grupo** para que el portafolio completo cumpla un **incremento de precio ponderado (WPI)** objetivo y tenga el mejor resultado posible en tres indicadores: Revenue, Volume y Value Share.

- **Criterio de decisión:** cascada jerárquica sin ponderaciones. Se maximiza Revenue; luego Volume entre las soluciones que pierden a lo más θ = 10 % de la distancia al óptimo de Revenue; y luego Value Share con los dos pisos anteriores. La ventana del WPI es [T, T+1].
- **Método propuesto:** recocido simulado por etapas (evaluación incremental, penalización continua de la ventana del WPI).
- **Referencias de comparación:** el modelo exacto (programación lineal entera mixta con HiGHS, vía `scipy.optimize.milp`) y un algoritmo genético con penalización binaria, que es la solución base de la guía del reto.
- **Incertidumbre:** simulación de Monte Carlo con ruido normal en el volumen de cada producto. La desviación (σ) y la correlación (ρ) del ruido son **supuestos del equipo**, no se estiman de los datos.
- **Aplicación web:** https://ensamble-precios.vercel.app/ (código en `app/`).
- **Repositorio:** https://github.com/LeninCabCol/Reto-Optimizacion-estocastica

## Datos confidenciales

Los dos CSV originales del socio formador (`Resultados de Optimizacion.csv` y `Resumen de Escenarios.csv`) **no están en el repositorio** y no deben subirse. Se colocan en `data/raw/` (la carpeta está excluida con `.gitignore`). El repositorio incluye solo la tabla agregada por escenario, `data/processed/escenarios_agregados.csv`, y los resultados de `results/`.

Qué se puede correr sin los CSV originales: leer los resultados de `results/`, las figuras de `docs/figuras/` y la aplicación de `app/`. Los scripts que reconstruyen los datos (`data.py`, `exacto*.py`, `sa*.py`, `ga*.py`, `montecarlo*.py`, `solucion_final.py`, `verificar_experimentos.py`, `escalabilidad.py`, `curva_wpi.py` y el cuaderno) los necesitan.

## Estructura

```
app/                 aplicación web (sitio estático HTML, CSS y JavaScript; ver app/README.md)
data/raw/            CSV originales (no se suben)
data/processed/      escenarios_agregados.csv (una fila por escenario)
docs/                figuras, modelo matemático (docs/entregable2/) y referencias
notebooks/           cuaderno reproducible: de los datos a la recomendación
results/             todos los resultados (cada archivo y su script: results/README.md)
src/                 código del proyecto
requirements.txt     versiones con las que se verificó el proyecto
```

## Código (`src/`)

| Script | Qué hace |
|---|---|
| `data.py` | Lee, valida y agrega los datos; escribe `data/processed/escenarios_agregados.csv`. |
| `evaluate.py` | Evaluador de portafolios: R, V, Value Share y WPI de un vector de escenarios. |
| `factibilidad.py` | WPI máximo y mínimo alcanzables y factibilidad por WPI objetivo. |
| `exacto.py`, `exacto_registro.py` | Cascada exacta con MILP; la segunda registra cada MILP (estado, tiempo, brecha). |
| `sa.py`, `sa_registro.py`, `sa_convergencia.py` | Recocido simulado por etapas; corridas con 30 semillas; trayectoria de convergencia. |
| `ga.py`, `ga_registro.py` | Algoritmo genético base. |
| `muestreo.py`, `curva_wpi.py` | Muestreo de portafolios uniformes y curva del WPI frente al objetivo. |
| `montecarlo.py`, `margen_seguridad.py`, `montecarlo_1000.py` | Ruido en el volumen, margen de seguridad y Monte Carlo con 1,000 simulaciones. |
| `escala.py`, `escalabilidad.py`, `instancias.py` | Instancias sintéticas y reales y pruebas de escalabilidad. |
| `comparacion_final.py`, `solucion_final.py`, `figuras_experimentos.py` | Tablas de comparación, solución final y figuras. |
| `entorno.py`, `linea_base.py`, `verificar_*.py` | Registro del equipo de cómputo, huellas de no regresión y verificaciones. |

## Cómo correr

Python 3.11 (los experimentos se corrieron con ese). Instalar y correr desde la carpeta del repo:

```bash
python -m pip install -r requirements.txt
PYTHONDONTWRITEBYTECODE=1 python src/exacto_registro.py       # cascada exacta registrada (≈ 2 min)
PYTHONDONTWRITEBYTECODE=1 python src/sa_registro.py           # recocido, 660 corridas (≈ 6 min)
```

El orden completo de los experimentos, el tiempo medido de cada uno y las semillas están en `results/README.md` y `results/exp_semillas.csv`. Los scripts que miden tiempos deben correr de uno en uno.

El cuaderno se ejecuta, desde la carpeta `notebooks/`, con:

```bash
python -m jupyter nbconvert --to notebook --execute --inplace experimentos_ensamble_precios.ipynb
```

Con `RECALCULAR_PESADO = False` (valor por omisión) recalcula en vivo una cascada exacta, 30 corridas del recocido y 1,000 simulaciones de Monte Carlo, y lee de `results/` lo que tarda más. Tarda unos 35 s en esta computadora.

## Verificación

`python src/verificar_experimentos.py` repite las cifras por otro camino (por ejemplo, recalcula los indicadores producto por producto desde el CSV original) y escribe `results/exp_verificacion.csv` y `results/exp_trazabilidad.csv`.

## Equipo de cómputo

Los tiempos de todos los experimentos se midieron en una laptop Dell G15 5530 (Intel Core i7-13650HX, 32 GB de RAM, Windows 11); el detalle está en `results/exp_entorno.csv`.
