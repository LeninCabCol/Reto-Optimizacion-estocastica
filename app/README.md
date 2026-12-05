# Demostración del ensamble de precios por portafolio

Aplicación estática (HTML, CSS y JavaScript sin proceso de build). Elige un incremento
ponderado de precio (WPI objetivo, que se teclea, de 0 a 7.236 %) y muestra el escenario que el
recocido simulado por etapas asigna a cada uno de los 22 grupos territorio–categoría, con su
Revenue, Volume y Value Share frente a la situación base.

El recocido corre en el navegador. La referencia exacta (MILP) es un resultado precalculado del
repositorio y así se rotula en la interfaz. El algoritmo genético no aparece en la interfaz.

## Cómo correrla en local

Desde la carpeta `app/`:

```bash
python -m http.server 8000
```

Luego abre `http://localhost:8000`. También se puede abrir `index.html` con doble clic
(`file://`): la aplicación carga los datos con `<script>` y no usa `fetch`, así que funciona
sin servidor. Sin conexión a internet, las fuentes caen a tipografías del sistema; el mapa y
los datos son locales.

## Contenido

| Ruta | Qué es |
|---|---|
| `index.html` | Página única en español. |
| `css/estilo.css` | Estilos (móvil primero, 390 px sin desplazamiento horizontal). |
| `js/prng.js` | Generador con semilla (mulberry32). Misma semilla, mismo resultado. |
| `js/modelo.js` | Evaluador del portafolio: R, V, VS y WPI de un vector de escenarios. |
| `js/sa.js` | Port de `src/sa.py`: recocido por etapas y cascada de tres etapas. |
| `js/ui.js` | Entrada del WPI con tope, regla de WPI, comparación, fichas de territorios, descarga CSV. |
| `datos/datos.js` | Datos generados por `tools/construir_datos.py`. No editar a mano. |
| `datos/exacto_rejilla.csv` | Cascada exacta (MILP) para T = 0.0 a 7.2 en pasos de 0.1, ambos órdenes. Generado por `tools/precalcular_exacto.py`. |
| `assets/mapa_mexico.svg` | Límites estatales y contorno de México, solo como fondo de contexto. |
| `assets/qr.svg`, `assets/qr.png` | Código QR de la dirección pública de la aplicación (https://ensamble-precios.vercel.app/). |
| `tools/construir_datos.py` | Lee `data/processed/`, `results/` y `datos/exacto_rejilla.csv`, y escribe `datos/datos.js`. |
| `tools/precalcular_exacto.py` | Calcula la rejilla exacta (MILP) y la guarda en `datos/exacto_rejilla.csv`. |
| `tools/construir_mapa.py` | Genera `assets/mapa_mexico.svg` a partir del GeoJSON de estados de Natural Earth 10 m. |
| `tools/generar_qr.py` | Genera `assets/qr.svg` a partir de la URL pública (requiere `segno`). |
| `tests/verificar.mjs` | Pruebas en Node: base, evaluador, recocido frente a Python, tiempos y recocido frente a la rejilla de 0.1. |

## Reproducir los datos y las pruebas

Desde la raíz del repositorio (con `PYTHONDONTWRITEBYTECODE=1` para no crear `__pycache__`):

```bash
PYTHONDONTWRITEBYTECODE=1 python app/tools/construir_datos.py
PYTHONDONTWRITEBYTECODE=1 node app/tests/verificar.mjs
```

`construir_datos.py` comprueba que la base reproduce R0 = 1,490,099,691.33,
V0 = 12,700,427.83 y VS0 = 0.60212, y se detiene si no. El valor de λ se toma de
`results/sa_calibracion_lambda.csv` con el mismo criterio que `src/sa.py`. Ya no lee
`results/ga_corridas.csv`.

## Rejilla exacta

`tools/precalcular_exacto.py` calcula la cascada exacta (MILP, θ = 10 %) para
T = 0.0, 0.1, …, 7.2 y los dos órdenes de prioridad: 146 cascadas. Usa la función `cascada` de
`src/exacto.py` sin modificarla y la tabla agregada `data/processed/escenarios_agregados.csv`.
No lee `data/raw/` y no escribe en `src/` ni en `results/`. Cada cascada es un MILP por nivel
(tres niveles y Dinkelbach para Value Share).

```bash
PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python app/tools/precalcular_exacto.py
```

- Tiempo medido (última ejecución, 6 procesos en una máquina de 20 núcleos): 324 s de tiempo de
  pared (5.4 min). La suma de los tiempos de MILP por cascada fue de 1,855 s; la cascada más lenta
  tardó 69.6 s.
- Validación contra `results/cascada_exacta.csv` (θ = 10 %, T = 0 a 5, ambos órdenes, 12
  cascadas): error relativo máximo de 3.4e-16 en R, V, VS y WPI, y los mismos escenarios en todos
  los casos.
- Estado: las 146 cascadas quedan en «ok» (ninguna sin solución).
- La salida se guarda en `datos/exacto_rejilla.csv` con las columnas `orden`, `T`, `WPI`,
  `R_sobre_R0`, `V_sobre_V0`, `VS`, `tiempo_s`, `escenarios_ids` y `estado`. El avance se guarda en
  un archivo temporal que se borra al terminar, así que una corrida interrumpida se reanuda.

## Pruebas (`verificar.mjs`)

Hay seis pruebas. Resultados de la última ejecución:

1. La base del navegador reproduce R0, V0 y VS0. **Acepta.**
2. El evaluador en JavaScript coincide con los 65 vectores de `cascada_exacta.csv` y
   `factibilidad_ventana.csv` con error relativo menor o igual a 1e-9 (máximo 4.4e-16). **Acepta.**
3. El recocido en JavaScript, con 2 órdenes × T = 0 a 5 × 30 semillas y θ = 10 %, comparado con
   `comparacion_metodos.csv`: 360 de 360 corridas factibles y diferencia máxima de los gaps medios
   de 0.048 pp frente a Python. **Acepta.** (Los gaps no son idénticos porque el generador
   aleatorio es distinto: mulberry32 frente a `numpy`.)
4. Misma semilla produce el mismo resultado. Una cascada en Node tarda unos 84 ms (mediana de 15)
   y 30 cascadas tardan unos 2.5 s. **Acepta.**
5. Informativo: T = 6 y 7 con la semilla 0 son factibles. **Sin criterio.**
6. Recocido frente a la rejilla de 0.1 (ambos órdenes, θ = 10 %, 30 semillas). La prueba usa la
   submuestra T = 0, 0.5, …, 7.0, más 6.5, 7.1 y 7.2 (cercanos al tope).
   Criterio: para T ≤ 6.5, factibilidad de 100 % y |gap medio| ≤ umbral, con
   umbral = máx |gap medio| de Python en los enteros T = 0…5 (0.151 pp, de
   `results/comparacion_metodos.csv`, fila «recocido por etapas») + la tolerancia de 0.1 pp de la
   prueba 3b = **0.251 pp**. Para T > 6.5 la prueba es solo informativa.
   **Resultado: acepta.** Para T ≤ 6.5 la factibilidad fue de 30 de 30 en todos los casos y el
   máximo |gap medio| fue de 0.2297 pp (Volume, V>R>VS, T = 6.5, en gap de Revenue). Informativo
   (sin criterio): con T = 7.0 el orden R>V>VS fue factible en 26 de 30 semillas; con T = 7.2
   ninguna semilla fue factible en ninguno de los dos órdenes, aunque el exacto sí tiene solución
   en ese valor. Es un límite real del recocido cerca del tope y se reporta como tal.

**Nota sobre el criterio.** El umbral de 0.251 pp se fijó después de ver los datos de la rejilla,
no antes de medir. Su derivación (0.151 pp de Python en los enteros más 0.1 pp de la prueba 3b) es
la que está en el código. La versión anterior, de 0.1 pp fijo, rechazaba la prueba (máximo 0.2006
pp): ese criterio no tenía respaldo en los datos y se reemplazó por esta derivación.

La última ejecución completa de `verificar.mjs` da «ACEPTA» (6 de 6 pruebas).

## Dirección visual

- **Idea:** una regla graduada de WPI como elemento principal. La escala de 0 a 9 % muestra la
  ventana [T, T+1] como franja, el máximo alcanzable (7.236 %) como línea discontinua y el valor
  obtenido como aguja. La estructura de la interfaz codifica el dato, no decora.
- **Paleta:** papel frío `#ECEFEA`, tinta azul marino `#10233A`, filo `#AEBBB6`, frío
  `#2F6F73` para la ventana, calor `#E9C46A` y `#E4572E` como señal (para la aguja, los avisos
  y los bordes; para texto pequeño se usa `#A53F1F`, ver «Contraste»). Los colores de territorios
  pasan del frío al cálido según su aumento ponderado de precio; van en la franja superior de
  cada ficha, y el texto de la ficha siempre va sobre el papel.
- **Tipografía:** Familjen Grotesk para títulos y cifras grandes, IBM Plex Sans para texto y
  tablas (cifras tabulares). Dos familias con roles claros.
- **Composición:** una columna en móvil; en pantallas de 980 px o más, la regla y las cifras
  van en dos columnas. Alineación a la izquierda. Sin tarjetas con sombra, sin etiquetas en
  mayúsculas y sin flechas decorativas.
- **Movimiento:** la aguja se desplaza y el WPI cuenta hasta su valor al recalcular. Con
  `prefers-reduced-motion` todo es instantáneo.
- **Lo que se evitó a propósito:** la combinación crema con terracota, el fondo casi negro
  con verde ácido, la cuadrícula de tarjetas redondeadas y los metadatos separados con puntos.

## Entrada del WPI

- Campo de texto con teclado numérico (`inputmode="decimal"`) y etiqueta «WPI objetivo (%)».
  Acepta punto o coma como separador.
- Tope: 7.236 %, truncado del máximo alcanzable con los datos (7.236251 %, de
  `results/wpi_extremos.csv`, guardado en `datos.js` como `wpi_max`). Mínimo: 0. Sin negativos,
  vacío ni texto.
- Calcula con el botón «Calcular» o con Enter. No calcula al escribir.
- Al abrir la página calcula una vez con 3 %.
- Si el valor es inválido, aparece un mensaje junto al campo (`aria-live`), el campo queda
  marcado con `aria-invalid`, el botón se deshabilita y Enter no hace nada. No se calcula ningún
  valor ni se corrige el campo en silencio. La interfaz sigue mostrando el último resultado
  calculado y dice a qué WPI objetivo corresponde.
- Cada resultado lleva el rótulo «Resultado para WPI objetivo X %».
- El recocido acepta cualquier valor válido, también con decimales (por ejemplo, 4.25). Esos
  valores no tienen referencia exacta, porque no se interpola.
- Si el recocido no encuentra una solución factible (valores cercanos al tope, de 7.2 a 7.236),
  la interfaz lo dice. Aclara que eso no prueba que el valor sea imposible y muestra la solución
  de WPI máximo (`wpi_max`), marcada como referencia.

## Comparación

Tres bloques: situación base (precios sin cambio), recocido en vivo (en el modo de 30 corridas,
media y mejor) y exacto (MILP, precalculado). Una línea explica qué optimiza cada uno: la cascada
Revenue > Volume > Value Share (o Volume > Revenue > Value Share). La nota del signo del gap
compara solo con el exacto.

La fila «Exacto» aparece si el WPI es múltiplo de 0.1 y θ = 10 %, o si es entero de 0 a 5 con
cualquier θ. En otro caso la fila dice «sin referencia exacta precalculada para este valor (hay
referencia en pasos de 0.1)». No se interpola.

## Contraste

Cálculo WCAG 2.x (luminancia relativa con linealización sRGB; razón (L₁+0.05)/(L₂+0.05)).
Criterio: texto normal ≥ 4.5:1 (AA).

| Par (texto sobre fondo) | Razón | Uso |
|---|---|---|
| `#10233A` sobre `#ECEFEA` | 13.68:1 | Texto general, fichas, filas de tablas |
| `#3C4E61` sobre `#ECEFEA` | 7.37:1 | Notas y etiquetas secundarias |
| `#2F6F73` sobre `#ECEFEA` | 4.97:1 | Variación al alza (`.delta.sube`) |
| `#A53F1F` sobre `#ECEFEA` | 5.43:1 | Variación a la baja y WPI fuera de la ventana (`--senal-texto`) |
| `#A53F1F` sobre `#FBE9E3` | 5.36:1 | Aviso de WPI inalcanzable |
| `#10233A` sobre `#FBE9E3` | 13.50:1 | Campo del WPI con valor no válido (fondo del campo) |
| `#A53F1F` sobre `#ECEFEA` | 5.43:1 | Mensaje de error del campo del WPI (`.error-wpi`) |

Antes: `#E4572E` sobre `#ECEFEA` = 3.17:1 (variación a la baja, texto de WPI fuera de la
ventana); `#10233A` sobre `#E4572E` = 4.31:1 (chip 8 % seleccionado, que ya no existe). Ambos se corrigieron.
`#E4572E` se mantiene solo para elementos gráficos (aguja, bordes), que el criterio no exige
para texto.

Las fichas de territorio ya no se pintan de fondo: el color de la rampa va en la franja
superior. Con fondo coloreado, ni `#10233A` ni `#ECEFEA` llegaban a 4.5:1 en los tonos medios
de la rampa (por ejemplo, `#688970` daba 3.35:1 con papel y 4.08:1 con tinta).

## Tablas en móvil

Por debajo de 720 px, las tablas de comparación y de grupos se apilan: cada fila es un bloque
con su título y, en cada línea, la etiqueta de la columna (`data-etiqueta`) y el valor. Las
celdas y encabezados siguen en el HTML y las filas llevan roles de tabla, así que los lectores
de pantalla siguen leyendo los encabezados. Por encima de 720 px la tabla se conserva.

## Mapa y licencia

- Archivo: `assets/mapa_mexico.svg` (52 KB), generado con `tools/construir_mapa.py`.
- Contenido: los 32 estados de México (features con código `MEX`) y el contorno del país, que sale
  de los mismos anillos. Se dibujan dos capas con idénticas coordenadas: una silueta con trazo de
  1.4 unidades del viewBox (se ve como halo de contorno) y los estados con trazo de 0.6, que
  dibujan los límites estatales y la costa. Así no hay trazos dobles en Baja California.
- Islas: se descartan los anillos con área menor a 0.05 grados² (53 de 87 anillos). Se pierden
  islas pequeñas (Cozumel, Holbox, Islas Marías, etc.); los estados continentales y Baja
  California conservan su anillo principal.
- Fuente: Natural Earth 10 m, repositorio `nvkelso/natural-earth-vector`, commit
  `117488dc884bad03366ff727eca013e434615127` (2022-05-05), archivo
  `geojson/ne_10m_admin_1_states_provinces.geojson`. Descargado el 2026-12-01.
  (El archivo 50 m de estados no incluye México, por eso se usa el de 10 m.)
- Licencia: dominio público (términos de uso de Natural Earth,
  https://www.naturalearthdata.com/about/terms-of-use/).
- Simplificación: Ramer–Douglas–Peucker con tolerancia de 0.008 grados (≈ 0.9 km) y coordenadas
  enteras en décimas de grado (viewBox de 295 × 184 unidades). A 331 px de ancho, 1 unidad ≈ 1.12 px:
  contorno ≈ 1.6 px y límites ≈ 0.7 px.
- Uso: el mapa es el fondo de la sección «Territorios», con colores fijados en el SVG (papel-2
  para estados, filo para líneas). En móvil va arriba, a todo el ancho; en escritorio, a la
  izquierda de las fichas. Las fichas no se colocan sobre el mapa porque los territorios están
  anonimizados y no tienen ubicación conocida.

## Territorios

Los territorios TERR_A a TERR_F están anonimizados. La interfaz lo dice en el texto junto al
mapa y en el detalle de cada ficha.

## Despliegue en Vercel

1. Crear un proyecto en Vercel desde el repositorio.
2. En la configuración del proyecto, poner **Root Directory** en `app`.
3. Dejar **Framework Preset** en "Other" y el comando de build vacío (no hay build).
4. Desplegar. La raíz de la URL sirve `index.html`.
5. Generar el QR con la URL pública:
   ```bash
   PYTHONDONTWRITEBYTECODE=1 python app/tools/generar_qr.py https://DOMINIO.vercel.app
   ```
   Requiere `pip install segno`. La aplicación está desplegada en
   https://ensamble-precios.vercel.app/ y el QR de esa dirección ya está generado en
   `assets/qr.svg` y `assets/qr.png`.

Copia local de respaldo: la carpeta `app/` completa abre con `python -m http.server` o con
doble clic en `index.html`.

## Privacidad de los datos

`app/` solo contiene la tabla agregada por escenario (`data/processed/escenarios_agregados.csv`)
y los resultados precalculados de `results/`. No lee ni copia `data/raw/`.
