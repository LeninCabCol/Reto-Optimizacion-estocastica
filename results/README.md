# Resultados — qué script produce cada archivo

Todos los scripts se corren desde la carpeta del repo, con `python src/<script>.py`. Las semillas están en el código. Cada script lee solo `data/raw/` (sin modificarlo) y escribe en `data/processed/`, `results/` o `docs/figuras/`.

| Archivo | Script | Contenido |
|---|---|---|
| `data/processed/escenarios_agregados.csv` | `src/data.py` | Una fila por escenario: R, V, num, VS, RM y valores base por grupo |
| `wpi_extremos.csv` | `src/factibilidad.py` | WPI máximo (7.2363 %) y mínimo (0 %) por Dinkelbach |
| `factibilidad_ventana.csv` | `src/factibilidad.py` | Factibilidad por T (0, 0.5, …, 8): distancia d*(T) y aviso si es infactible |
| `competencia_correlacion.csv` | `src/competencia.py` | Correlación Pearson y Spearman entre R/R0, V/V0 y VS (muestras de Monte Carlo) |
| `vtm_pi_categoria.csv` | `src/competencia.py` | π_{c→c'}: fracción de Σ\|vtm\| por categoría de origen (tabla descriptiva, no entra al modelo) |
| `vtm_signos.csv` | `src/competencia.py` | Conteo de signos de las 65,350 celdas vtm |
| `montecarlo_factibilidad.csv` | `src/muestreo.py` | Proporción factible por T con IC de Wilson al 95 %, y comparación con el óptimo exacto |
| `montecarlo_resumen.csv` | `src/muestreo.py` | Media, desviación y percentiles de R/R0, V/V0, VS, WPI (todas, factibles e infactibles por T) |
| `montecarlo_histograma_wpi.csv` | `src/muestreo.py` | Histograma del WPI (bins de 0.1 pp) |
| `../docs/figuras/montecarlo_histograma_wpi.png` | `src/muestreo.py` | Figura del histograma del WPI |
| `max_revenue_exacto.csv` | `src/exacto.py` | Máximo exacto de Revenue por T, con los valores de referencia de un cálculo previo |
| `cascada_exacta.csv` | `src/exacto.py` | Cascada exacta: 2 órdenes × 4 θ × 6 T (48 filas, con escenarios elegidos) |
| `verificacion_lagrange.csv` | `src/verificar_exacto.py` | Cota superior de Lagrange frente al MILP (verificación independiente) |
| `verificacion_volumen_menor_base.csv` | `src/verificar_exacto.py` | Fracción de escenarios con volumen menor a la base (98.30 % estricto; 98.64 % ≤) |
| `sa_calibracion_lambda_corridas.csv` | `src/sa.py` | Corridas de calibración de λ (semillas 100–104; m·λ₀ para m en {0.5,1,2,5,10}) |
| `sa_calibracion_lambda.csv` | `src/sa.py` | Resumen por multiplicador: tasa factible y error medio de VS; elegido m = 2 (λ = 0.021878) |
| `sa_corridas.csv` | `src/sa.py` | 1,440 corridas: 30 semillas × T ∈ {0..5} × 2 órdenes × θ ∈ {0,5,10,20} %, con solución, valores y evaluaciones |
| `ga_corridas.csv` | `src/ga.py` | Algoritmo genético base (maximiza R, penalización binaria): 30 semillas × T |
| `resultados_por_T.csv` | `src/resultados.py` | Por T y orden (θ = 10 %): mejor de 30 semillas del recocido y solución exacta (vector, WPI, R, V, VS, cumple) |
| `comparacion_metodos.csv` | `src/resultados.py` | Recocido, GA y MILP: tasa factible, gaps medios/mín/máx en R, V y VS, evaluaciones y tiempo |
| `sensibilidad_theta.csv` | `src/resultados.py` | Recocido para θ ∈ {0, 5, 10, 20} % frente a la cascada exacta del mismo θ |
| `escala_resultados.csv` | `src/escala.py` | Réplicas 1×, 10× y 100× con datos sintéticos: tiempos del evaluador, recocido (una etapa) y MILP (una etapa, límite 300 s) |
| (verificación) | `src/verificar_sa.py` | Criterios de aceptación del recocido y reproducibilidad de tres corridas |
| `mc_ruido_ancla_sigma.csv` | `src/montecarlo.py` | Ancla de σ: mediana y cuartiles del cambio relativo del volumen en las filas con aumento de precio |
| `mc_ruido_soluciones.csv` | `src/montecarlo.py` | Ruido normal en el volumen para las 24 soluciones de `resultados_por_T.csv` (6 configuraciones, 144 filas): media, desviación y percentiles de R, V, VS y WPI, y probabilidad de la ventana [T, T+1] |
| `mc_margen_seleccion.csv` | `src/margen_seguridad.py` | Margen de seguridad evaluado por orden, T y método: probabilidad mínima sobre ρ con σ = 10 %, costo en Revenue y margen elegido |
| `mc_margen_soluciones.csv` | `src/margen_seguridad.py` | Las 24 soluciones elegidas con margen, evaluadas con ruido en el volumen (144 filas) |
| `mc_verificacion.csv` | `src/verificar_montecarlo.py` | Resultados de las pruebas A1–A10 (ruido en el volumen) y B1–B5 (margen de seguridad) |
| `../docs/figuras/mc_ruido_prob_vs_margen.png` | `src/margen_seguridad.py` | Probabilidad mínima de cumplir la ventana frente al margen, por T y orden |
| `../docs/figuras/mc_ruido_wpi_nominal_vs_robusta.png` | `src/margen_seguridad.py` | Distribución del WPI con ruido: solución exacta sin margen frente a la elegida con margen (orden R>V>VS, T = 4) |

## Semillas y parámetros fijos

- Muestreo Monte Carlo (`src/muestreo.py` y `src/competencia.py`): `SEMILLA_MUESTREO = 20261127`, N = 10⁷, bloques de 250,000.
- Verificación del evaluador (`src/evaluate.py`): `SEMILLA_VERIFICACION = 0`.
- MILP (`src/factibilidad.py` y `src/exacto.py`): `mip_rel_gap = 1e-9`, límite de 600 s por problema.
- Cascada: θ ∈ {0, 5, 10, 20} %; θ = 10 % es el caso base.
- Recocido: 30 semillas de evaluación (0 a 29) y 5 de calibración (100 a 104).
- Algoritmo genético: 30 semillas (0 a 29), población 200 y 1,000 generaciones.
- Ruido en el volumen (`src/montecarlo.py`): `SEMILLA_RUIDO = 20261129`, N = 10⁵ simulaciones por solución y configuración, σ ∈ {5 %, 10 %}, ρ ∈ {0, 0.5, 1} (correlación dentro de cada grupo territorio–categoría).
- Margen de seguridad (`src/margen_seguridad.py`): márgenes {0, 0.05, 0.10, 0.15, 0.20, 0.30} pp en ambos extremos de la ventana; probabilidad objetivo 0.95 sobre ρ con σ = 10 %.

Los archivos `mc_ruido_*` y `mc_margen_*` corresponden al ruido normal en el volumen (los `montecarlo_*` son del muestreo de soluciones aleatorias). Con ruido de media cero, el valor esperado de Revenue y Volume coincide con el determinista; el ruido aporta dispersión y probabilidad de cumplir el WPI.

## Reproducibilidad

Los CSV de la cascada exacta y de la factibilidad se generaron dos veces y son idénticos, salvo la columna `tiempo_s` (tiempos de cómputo). Los resultados de Monte Carlo se generaron con semilla fija; no se volvieron a generar en una segunda corrida independiente.

## Calibración del recocido

- **λ₀** = 2 × pendiente máxima de R/R0 frente a WPI entre óptimos exactos consecutivos del máximo de Revenue (`max_revenue_exacto.csv`). Pendiente = 0.0054695 por pp; λ₀ = 0.0109391.
- **Barrido de λ** en semillas 100–104, caso R > V > VS con θ = 10 %. Criterio fijado antes de correr: (1) tasa de factibilidad de la cascada; (2) en empate, error absoluto medio de VS frente al exacto. Todos los multiplicadores dieron tasa 100 %; el desempate eligió m = 2.
- **Temperatura inicial T₀** en cada etapa y cada corrida: bisección sobre log10(T₀) para que ~80 % de los movimientos aleatorios desde estados uniformes sean aceptados (criterio de Metropolis). Ejemplo: T₀ = 0.00155 (T = 0) y 0.00132 (T = 3) en la etapa 1 con semilla 0.
