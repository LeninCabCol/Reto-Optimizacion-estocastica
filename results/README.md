# Resultados: qué script produce cada archivo

Los scripts se corren desde la carpeta del repo con `python src/<script>.py`, y las semillas están en el código. Lo único que leen de los datos originales es `data/raw/`, sin modificarlo, y escriben en `data/processed/`, `results/` o `docs/figuras/`.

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
| `exp_linea_base_hashes.csv` | `src/linea_base.py` | Suma SHA-256 de los archivos validados antes de los experimentos de entrega, para comprobar que no cambiaron |
| `exp_entorno.csv` | `src/entorno.py` | Computadora y software con los que se midieron los tiempos; lo que no se pudo verificar está marcado |
| `exp_instancias.csv` | `src/instancias.py` | Tamaño de cada instancia: I1 real, I2 e I3 sintéticas (10× y 100×) y subinstancias reales S1 a S6 |
| `exp_exacto_registro.csv` | `src/exacto_registro.py` | Cada MILP de la cascada exacta: estado, tiempo, brecha y cota reportados por HiGHS (84 filas: 80 óptimos y 4 infactibles). Brecha relativa máxima reportada por HiGHS en los óptimos: 1.47e-08 (dos casos por encima de 1e-9: 1.47e-08 y 3.43e-09; la prueba E3b usa como criterio ≤ 1e-6). Los tiempos son de esta corrida (equipo en `exp_entorno.csv`); `cascada_exacta.csv` registra otros tiempos, medidos en otro momento y condición, y no se comparan |
| `exp_exacto_cascada.csv` | `src/exacto_registro.py` | Cascada exacta sin caché, T = 0 a 8 y ambos órdenes: valores, tiempos, umbrales y productos afectados. Los tiempos son de esta corrida (ver la nota de `exp_exacto_registro.csv`) |
| `exp_sa_corridas.csv` | `src/sa_registro.py` | 660 corridas del recocido (30 semillas × 11 valores de T × 2 órdenes), con tiempos medidos de una en una |
| `exp_sa_resumen.csv` | `src/sa_registro.py` | Mejor, peor, media, mediana, desviación, coeficiente de variación, tiempos, % factible y brechas frente al exacto. `semilla_mejor` y `semilla_peor` usan el orden lexicográfico por indicador del orden de prioridad (columnas `R_sobre_R0` o `V_sobre_V0`, luego `VS`, todas descendentes; se toma el primer índice). **No es la regla de `resultados_por_T.csv` ni de `exp_soluciones_T0a5.csv`**, que toman la factible de mayor Value Share. Comprobado sobre `exp_sa_corridas.csv`: en los 18 pares (orden, T) con factibles, `semilla_mejor` coincide con la regla lexicográfica en 18 y con la de Value Share en 0; en T = 0 a 5 la regla de Value Share coincide con `resultados_por_T.csv` en 12 de 12 |
| `exp_sa_parametros.csv` | `src/sa_registro.py` | Parámetros del recocido (iteraciones, enfriamiento, λ, criterio de paro) |
| `exp_sa_convergencia.csv` | `src/sa_convergencia.py` | Trayectoria de cada etapa cada 1,000 iteraciones (T = 3 y 5; 30 semillas) |
| `exp_sa_convergencia_finales.csv` | `src/sa_convergencia.py` | Solución final de cada corrida de la trayectoria (coincide con `exp_sa_corridas.csv`) |
| `exp_ga_corridas.csv` | `src/ga_registro.py` | Algoritmo genético: 30 semillas × 9 valores de T |
| `exp_ga_parametros.csv` | `src/ga_registro.py` | Parámetros del algoritmo genético |
| `exp_curva_exacta.csv` | `src/curva_wpi.py` | Cascada exacta para T = 0 a 7.2 en pasos de 0.1 (tomada de la rejilla de la aplicación tras verificarla; sin su columna de tiempo) |
| `exp_curva_sa.csv` | `src/curva_wpi.py` | Recocido en la malla de T (0, 0.5, …, 7, 7.1, 7.2, 7.5): tasa factible, medias y desviaciones |
| `exp_factibilidad_muestreo.csv` | `src/curva_wpi.py` | Proporción de portafolios uniformes con WPI en [T, T+1] (N = 10⁷) y combinaciones factibles estimadas |
| `exp_factibilidad_resumen.csv` | `src/curva_wpi.py` | WPI bajo, medio, alto, cercano al límite e infactible: factibilidad, valores, tiempos y tasas de cada método. La columna `nota` separa dos casos: "recocido: 0 de N corridas factibles" (ninguna corrida factible del recocido en ese T) y "celdas vacías: el método no se ejecutó en este T". Una celda vacía no significa que no haya solución: en T = 7.2 el genético, el muestreo y la distancia no se corrieron (la solución exacta sí es factible) |
| `exp_escalabilidad.csv` | `src/escalabilidad.py` | Por instancia: tiempos del MILP y del recocido, estados, brechas y tamaño del problema. `MILP_llego_al_limite` es `MILP_status_highs == 1`: la fila de nivel 1 de I3 (`solo nivel 1 con límite de tiempo`, límite 600 s) terminó en estado óptimo, en 135.217 s. La fila con `MILP_modo` = "cascada completa (límite por nivel 600 s)" es la cascada completa de I3 (nivel 1, nivel 2 y tres iteraciones de Dinkelbach en el nivel 3): 5 MILP, todos óptimos, tiempo total 1527.165 s (por MILP, en `MILP_niveles_tiempo_s`), con el detalle por nivel en las columnas `MILP_niveles_*`. Esta fila la produce `escalabilidad_i3.py`, que se corre aparte (ver la tabla de tiempos); su nivel 1 coincide con la fila de nivel 1 (`MILP_R_nivel1_sobre_R0`) |
| `exp_comparacion_exacto_vs_sa.csv` | `src/comparacion_final.py` | Exacto vs recocido vs genético: mejor, promedio, WPI, brecha (absoluta y firmada), tiempo y % factible. En la fila "Recocido", `mejor_*` es la corrida factible de mayor Value Share (la misma regla de `resultados_por_T.csv`); las brechas medias usan todas las corridas factibles. En el genético, `mejor_*` es la de mayor Revenue |
| `exp_soluciones_T0a5.csv` | `src/comparacion_final.py` | Soluciones finales por T (vector de escenarios, WPI, Revenue, Volume, Value Share, cumple); T = 7.5 sin solución. El mejor recocido es el de mayor Value Share entre las factibles, igual que en `resultados_por_T.csv` (prueba E12) |
| `exp_mc1000_soluciones.csv` | `src/montecarlo_1000.py` | Monte Carlo con 1,000 simulaciones para 48 soluciones y 6 configuraciones: estadísticos, IC95 y probabilidades. Las soluciones de recocido son las de `resultados_por_T.csv` (no se re-seleccionan). `P_R_ge_Rtol` y `P_V_ge_Vtol` son la probabilidad de cada piso por separado. Nota sobre `P_factible_completa`: los pisos `R_tol` y `V_tol` salen de la cascada exacta del mismo orden y T, y la solución óptima queda justo sobre ellos. Con ruido de media cero, alrededor de la mitad de las simulaciones cae bajo cada piso (mediana de `P_R_ge_Rtol` 0.5025 y de `P_V_ge_Vtol` 0.4885 en las 48 filas con σ = 10 %, ρ = 0.5), así que `P_factible_completa` es baja: entre 0.111 y 0.526 en las 288 filas. `P_wpi` (la probabilidad de cumplir el WPI) va de 0.467 a 1.0 en las 186 filas sin margen y de 0.948 a 1.0 en las 102 filas con margen de seguridad (`margen_pp` > 0) |
| `exp_mc1000_simulaciones_final.csv` | `src/montecarlo_1000.py` | Valor de cada una de las 1,000 simulaciones de las tres soluciones finales (T = 3) |
| `exp_mc1000_vs_100k.csv` | `src/montecarlo_1000.py` | Comparación de los estadísticos de 1,000 con los de 100,000 simulaciones |
| `exp_solucion_final_grupos.csv` | `src/solucion_final.py` | Solución final por territorio y categoría: precio base y recomendado (promedios ponderados), ingreso estimado |
| `exp_solucion_final_resumen.csv` | `src/solucion_final.py` | Indicadores del portafolio de la solución final (recocido con margen y exacto) |
| `exp_solucion_final_vtm.csv` | `src/solucion_final.py` | Transferencias de volumen (`vtm_*`) de los escenarios elegidos; descriptivas, no entran al modelo |
| `exp_solucion_final_no_optimizados.csv` | `src/solucion_final.py` | Productos cuyo precio recomendado es igual al base y su diferencia de volumen |
| `exp_verificacion.csv` | `src/verificar_experimentos.py` | Pruebas de los experimentos de entrega (E1 a E13 con sus variantes, E5b, E5c, E15 y E16). En la última corrida, 24 de 24 cumplen |
| `exp_trazabilidad.csv` | `src/verificar_experimentos.py` | Cifras principales: valor, archivo, columna y fórmula |
| `exp_semillas.csv` | (manual) | Todas las semillas usadas en los experimentos de entrega |
| `../docs/figuras/exp_f1_convergencia.png` … `exp_f7_portafolio.png` | `src/figuras_experimentos.py` | Las siete figuras de los experimentos de entrega |
| `../notebooks/experimentos_ensamble_precios.ipynb` | (cuaderno) | Recorrido reproducible de datos a recomendación. Salidas guardadas con Python 3.11.0, numpy 2.4.4, pandas 3.0.2, scipy 1.15.3 y matplotlib 3.10.8, ejecutado con un kernel que apunta al Python 3.11 del proyecto. Los tiempos que imprimen las celdas son de esa ejecución |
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

- Experimentos de entrega: recocido y genético con semillas 0 a 29 (`exp_*`); réplicas sintéticas I2 e I3 con la semilla 20261128 (`src/escala.py`); ruido en el volumen con N = 1,000 en `src/montecarlo_1000.py`, con semilla base 20261129 y familia (tipo) 3, distinta de las tres que se usaron con N = 100,000. La lista completa está en `exp_semillas.csv`.

Los archivos `mc_ruido_*` y `mc_margen_*` son del ruido normal en el volumen; los `montecarlo_*` son del muestreo de soluciones aleatorias. Como el ruido tiene media cero, el valor esperado de Revenue y Volume es el mismo que el determinista. Lo que aporta el ruido es la dispersión y la probabilidad de cumplir el WPI.

## Experimentos de entrega (archivos `exp_*`)

Se corren desde la carpeta del repo con `PYTHONDONTWRITEBYTECODE=1 python src/<script>.py`, en este orden, porque cada uno lee lo que necesita del anterior. Los de recocido, MILP y escalabilidad miden tiempos, así que hay que correrlos de uno en uno y sin otros procesos pesados. Las semillas están todas en `exp_semillas.csv`.

| Orden | Script | Tiempo de pared en la computadora del equipo |
|---|---|---|
| 1 | `linea_base.py guardar` y `entorno.py`, `instancias.py` | segundos (no medido) |
| 2 | `exacto_registro.py` | 117 s |
| 3 | `sa_registro.py` | 340 s |
| 4 | `sa_convergencia.py`, `ga_registro.py`, `curva_wpi.py` | no medido (minutos) |
| 5 | `escalabilidad.py` | 513 s (suma de los tiempos por instancia que imprime el script) |
| 5b | `escalabilidad_i3.py` | 1527.165 s (cascada completa de I3 con límite de 600 s por MILP; corrida aparte, sin otros procesos; el valor es `MILP_tiempo_total_s` de su fila en `exp_escalabilidad.csv`; con `--desde-json` no se vuelve a medir) |
| 6 | `montecarlo_1000.py` | 4.2 s la parte de simulación (última corrida) |
| 7 | `comparacion_final.py`, `solucion_final.py`, `figuras_experimentos.py` | segundos (no medido) |
| 8 | `verificar_experimentos.py` | segundos (no medido) |

`montecarlo_1000.py` y `solucion_final.py` necesitan `data/raw/`, es decir, los CSV originales, que son confidenciales y no están en el repo. `solucion_final.py` también escribe un detalle por producto en `salidas_locales/`, fuera del repo, y esa carpeta no se debe subir.

En los CSV con tiempos (`exp_exacto_*`, `exp_sa_*`, `exp_ga_*`, `exp_escalabilidad.csv`) las columnas de tiempo cambian de una corrida a otra; las soluciones y los valores, no.

## Reproducibilidad

Los CSV de la cascada exacta y de la factibilidad se generaron dos veces y salieron idénticos, salvo la columna `tiempo_s`. Los de Monte Carlo se generaron con semilla fija, pero no se repitieron en una segunda corrida independiente.

## Calibración del recocido

- **λ₀** es 2 veces la pendiente máxima de R/R0 frente a WPI entre óptimos exactos consecutivos del máximo de Revenue (`max_revenue_exacto.csv`). La pendiente es 0.0054695 por pp y λ₀ = 0.0109391.
- **Barrido de λ** con las semillas 100–104, en el caso R > V > VS con θ = 10 %. El criterio se fijó antes de correr: primero la tasa de factibilidad de la cascada y, si empatan, el error absoluto medio de VS frente al exacto. Todos los multiplicadores dieron 100 % de factibilidad y el desempate eligió m = 2.
- **Temperatura inicial T₀:** en cada etapa y en cada corrida se busca, por bisección sobre log10(T₀), que se acepte cerca de 80 % de los movimientos aleatorios desde estados uniformes (criterio de Metropolis). Por ejemplo, en la etapa 1 con la semilla 0, T₀ = 0.00155 con T = 0 y 0.00132 con T = 3.
