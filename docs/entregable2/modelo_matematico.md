# Modelo matemático — Entregable 2 (borrador de la sección del documento)

Método jerárquico (cascada de prioridades) con tolerancia, **sin ponderaciones numéricas**. Todo número citado sale de `data/processed/escenarios_agregados.csv` (construido por `src/data.py`) o de los archivos de `results/` indicados.

## 1. Conjuntos

| Símbolo | Definición | Valor en los datos | Fuente |
|---|---|---|---|
| `G` | Grupos territorio–categoría, ordenados alfabéticamente por `(id_optimizacion, territorio, categoria)`. Índice `g = 0, …, 21` | 22 grupos | `src/data.py` |
| `S_g` | Escenarios disponibles del grupo `g`, ordenados por su ID | `n_g` entre 4 y 865; suma 6,535 | `escenarios_agregados.csv` |
| `I_g` | Productos del grupo `g` | Entre 1 y 50 por grupo; 182 productos únicos y 456 combinaciones producto–territorio | `Resultados de Optimizacion.csv` |
| `C` | Categorías | 10 (CAT_A … CAT_J) | `Resultados de Optimizacion.csv` |
| `K` | Territorios | 6 (TERR_A … TERR_F) | `Resultados de Optimizacion.csv` |
| `𝒯` | Valores de WPI objetivo | `{0, 1, 2, 3, 4, 5}` % | Valores a reportar |

El orden canónico de los grupos define el orden del vector solución `x = [e_1, …, e_G]`.

## 2. Parámetros

**Por escenario `s` del grupo `g`** (decisiones D1, D1b y D4 del Entregable 1):

| Parámetro | Definición | Fuente |
|---|---|---|
| `R_{g,s}` | `Σ_{i∈I_g} p_{i,s}·q_{i,s}` (ingreso = precio simulado × volumen optimizado) | `precio_simulado`, `volumen_opt` |
| `V_{g,s}` | `Σ_{i∈I_g} q_{i,s}` | `volumen_opt` |
| `num_{g,s}` | `Σ_{i∈I_g} δ_{i,s}·p_{i,s}·q_{i,s}`, con `δ_{i,s} = p_{i,s}/p⁰_i − 1` | `precio_base`, `precio_simulado` |
| `VS_{g,s}` | Value Share del grupo en el escenario | `value_share_opt` (constante dentro del escenario) |
| `RM_{g,s}` | `R_{g,s} / VS_{g,s}` (mercado estimado) | — |

**Base por grupo** (precio y volumen base): `R⁰_g = Σ_i p⁰_i·q⁰_i`, `V⁰_g = Σ_i q⁰_i`, `RM⁰_g = R⁰_g / VS⁰_g`.

**Base del portafolio:** `R₀ = Σ_g R⁰_g = 1,490,099,691.33`; `V₀ = Σ_g V⁰_g = 12,700,427.83`; `VS₀ = R₀ / Σ_g RM⁰_g = 0.60212`.

**Escenario base (D7):** el escenario en el que ningún producto cambia de precio. Hay exactamente uno por grupo (22 en total).

**Parámetros de decisión del método:**

| Parámetro | Valor de referencia | Descripción |
|---|---|---|
| `T` | `∈ {0,…,5}` % | WPI objetivo. La ventana de factibilidad es `[T, T+1]` |
| `θ` | 10 % (sensibilidad: 0, 5, 10, 20 %) | Tolerancia de cada nivel de la cascada |
| Orden de prioridad | `R > V > VS` (principal); `V > R > VS` (comparación) | Ordinal, sin pesos |

**Nivel de competencia (parámetro pedido por la materia).** Interpretación del equipo, no confirmada con los profesores: la competencia es el **conflicto entre indicadores** y la "ponderación" es el **orden de prioridad**. Su valor se entrega en `results/competencia_correlacion.csv` (correlaciones entre `R/R0`, `V/V0` y `VS` en la muestra de 10⁷ soluciones). Las transferencias de volumen (VTM) no entran al modelo (decisión D3); se presentan como tabla descriptiva π_{c→c'} en `results/vtm_pi_categoria.csv`.

## 3. Variables de decisión

```
x_{g,s} ∈ {0, 1}      para cada grupo g y escenario s ∈ S_g
```

`x_{g,s} = 1` si el escenario `s` es el elegido en el grupo `g`. Restricción estructural:

```
Σ_{s∈S_g} x_{g,s} = 1    ∀ g ∈ G
```

Los indicadores del portafolio son **funciones** de `x`, no variables:

```
R(x)   = Σ_g Σ_s x_{g,s} R_{g,s}
V(x)   = Σ_g Σ_s x_{g,s} V_{g,s}
num(x) = Σ_g Σ_s x_{g,s} num_{g,s}
WPI(x) = 100 · num(x) / R(x)                         (decisión D1b)
VS(x)  = R(x) / Σ_g Σ_s x_{g,s} RM_{g,s}              (decisión D4)
```

## 4. Restricción de la ventana de WPI

Para un WPI objetivo `T`, la solución es factible si `T ≤ WPI(x) ≤ T+1`. Como `R(x) > 0`, la ventana es lineal en `x`:

```
Σ_g Σ_s x_{g,s} · ( num_{g,s} − (T/100)·R_{g,s} ) ≥ 0       (cota inferior)
Σ_g Σ_s x_{g,s} · ( num_{g,s} − ((T+1)/100)·R_{g,s} ) ≤ 0    (cota superior)
```

La violación en puntos porcentuales de una solución es `d(x) = max(0, T − WPI(x), WPI(x) − (T+1))`.

## 5. Función objetivo: cascada jerárquica sin pesos

Cada nivel es un problema con restricciones lineales. Se resuelven en orden, con el mismo conjunto de restricciones de ventana en todos los niveles.

**Nivel 1.** Maximizar el primer indicador `a`:

```
max  a(x)        s.a.  Σ_s x_{g,s} = 1 ∀g,  ventana de WPI
```

Sea `a*` el óptimo y `a_tol = a* − θ·|a* − a₀|`, donde `a₀` es el valor de la solución base.

**Nivel 2.** Maximizar el segundo indicador `b`:

```
max  b(x)        s.a.  a(x) ≥ a_tol,  ventana de WPI
```

Sea `b*` el óptimo y `b_tol = b* − θ·|b* − b₀|`.

**Nivel 3.** Maximizar Value Share:

```
max  VS(x)       s.a.  a(x) ≥ a_tol,  b(x) ≥ b_tol,  ventana de WPI
```

`VS` es un cociente. Se maximiza con Dinkelbach sobre MILPs lineales: a partir de `λ = VS(x⁽⁰⁾)`, se resuelve `max Σ x (R − λ·RM)` con las mismas restricciones; `λ` se actualiza con `VS` de la solución obtenida hasta que deja de mejorar.

**Por qué en etapas y no con una sola función.** Comparar soluciones "con tolerancia" no es transitivo, así que no se puede usar una comparación directa. Cada nivel es un problema de optimización normal .

**Por qué no hay pesos.** Los indicadores se ordenan por prioridad (directriz del profesor). El único número del método es `θ`, que se reporta con sensibilidad.

## 6. Problema de referencia exacto

Cada nivel se resuelve como un MILP con `scipy.optimize.milp` (HiGHS), con `mip_rel_gap = 1e-9`. El valor por defecto de HiGHS (1e-4) no garantiza optimalidad exacta; `src/verificar_exacto.py` muestra que con ese valor se obtiene la cifra de referencia previa para T = 0, que resultó subóptima en 2·10⁻⁵ relativo (ver el reporte de resultados).

## 7. Supuestos y decisiones (a justificar en el documento)

| Supuesto o decisión | Justificación |
|---|---|
| `R = precio × volumen` (D1) | Los CSV no traen columna de ingreso; es consistente con el PDF |
| WPI con pesos `R` del escenario elegido (D1b) | `M_i` es el peso dentro de la solución evaluada |
| `VS = ΣR/ΣRM` (D4) | Aproximación del PDF; no se suman Value Share de grupos |
| Sin productos "sin optimización" (D2) | No existen en los datos; un precio sin cambio es `δ = 0` |
| VTM fuera del modelo (D3) | Su signo es ambiguo (99.9 % negativas entre las no nulas) y no se pueden asignar a un grupo |
| Orden `R > V > VS` y `V > R > VS` | Revenue es la solución base de Arca; Volume entra en conflicto con él; VS casi no varía |
| `θ = 10 %` (sensibilidad 0, 5, 10, 20 %) | Sacrificio pequeño y conservador; sin tolerancia la cascada no pasa del primer nivel |
| Escenario base por `precio_simulado = precio_base` (D7) | En 7 de 22 grupos el escenario 0 no es el base (verificado en `escenarios_agregados.csv`: el escenario 0 es base en 15 grupos) |

## 8. Fuera del modelo de la Etapa 2

- Penalización continua del WPI (D6): solo se usa en el recocido, no en los MILP.
- Ruido en el volumen (Monte Carlo con ruido en el volumen): no entra al modelo de optimización. Se aplica después de la búsqueda para evaluar las soluciones (valor esperado, dispersión y probabilidad de cumplir la ventana del WPI) y para elegir el margen de seguridad; ver `src/montecarlo.py` y `src/margen_seguridad.py`.
- Frente de Pareto por ε-constraint: queda opcional para la Etapa 3.
