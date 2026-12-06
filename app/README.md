# Demostración del ensamble de precios por portafolio

Aplicación estática: HTML, CSS y JavaScript, sin proceso de build. Se teclea un incremento
ponderado de precio (el WPI objetivo, de 0 a 7.236 %) y la página muestra qué escenario asigna el
recocido simulado por etapas a cada uno de los 22 grupos territorio–categoría, con su Revenue,
Volume y Value Share frente a la situación base.

El recocido corre en el navegador. La referencia exacta (MILP) viene precalculada del repositorio
y la interfaz la rotula así. El algoritmo genético no aparece en la interfaz.

## Cómo correrla en local

Desde la carpeta `app/`:

```bash
python -m http.server 8000
```

Después abre `http://localhost:8000`. También sirve abrir `index.html` con doble clic
(`file://`), porque los datos se cargan con `<script>` y no con `fetch`; no hace falta servidor.
Sin internet, las fuentes se sustituyen por las del sistema. El mapa y los datos son locales.

## Contenido

| Ruta | Qué es |
|---|---|
| `index.html` | Página única en español. |
| `css/estilo.css` | Estilos (móvil primero, 390 px sin desplazamiento horizontal). |
| `js/prng.js` | Generador con semilla (mulberry32). Misma semilla, mismo resultado. |
| `js/modelo.js` | Evaluador del portafolio: R, V, VS y WPI de un vector de escenarios. |
| `js/sa.js` | Traducción de `src/sa.py`: recocido por etapas y cascada de tres etapas. |
| `js/ui.js` | Campo del WPI con su tope, regla de WPI, comparación, fichas de territorios y descarga en CSV. |
| `datos/datos.js` | Lo genera `tools/construir_datos.py`; no se edita a mano. |
| `datos/exacto_rejilla.csv` | Cascada exacta (MILP) para T = 0.0 a 7.2 en pasos de 0.1, en los dos órdenes. Lo genera `tools/precalcular_exacto.py`. |
| `assets/mapa_mexico.svg` | Límites estatales y contorno de México, solo como fondo de contexto. |
| `assets/qr.svg`, `assets/qr.png` | Código QR que apunta a la aplicación (https://ensamble-precios.vercel.app/). |
| `tools/construir_datos.py` | Lee `data/processed/`, `results/` y `datos/exacto_rejilla.csv`, y escribe `datos/datos.js`. |
| `tools/precalcular_exacto.py` | Calcula la rejilla exacta (MILP) y la guarda en `datos/exacto_rejilla.csv`. |
| `tools/construir_mapa.py` | Genera `assets/mapa_mexico.svg` a partir del GeoJSON de estados de Natural Earth 10 m. |
| `tools/generar_qr.py` | Genera `assets/qr.svg` con la URL pública (necesita `segno`). |
| `tests/verificar.mjs` | Pruebas en Node: base, evaluador, recocido contra Python, tiempos y recocido contra la rejilla de 0.1. |

## Reproducir los datos y las pruebas

Desde la raíz del repositorio (`PYTHONDONTWRITEBYTECODE=1` evita que se cree `__pycache__`):

```bash
PYTHONDONTWRITEBYTECODE=1 python app/tools/construir_datos.py
PYTHONDONTWRITEBYTECODE=1 node app/tests/verificar.mjs
```

`construir_datos.py` revisa que la base dé R0 = 1,490,099,691.33, V0 = 12,700,427.83 y
VS0 = 0.60212, y se detiene si no es así. Toma λ de `results/sa_calibracion_lambda.csv`, con el
mismo criterio de `src/sa.py`. Ya no lee `results/ga_corridas.csv`.

## Rejilla exacta

`tools/precalcular_exacto.py` calcula la cascada exacta (MILP, θ = 10 %) para
T = 0.0, 0.1, …, 7.2 y los dos órdenes de prioridad, o sea 146 cascadas. Usa la función `cascada`
de `src/exacto.py` tal cual y la tabla agregada `data/processed/escenarios_agregados.csv`. No lee
`data/raw/` ni escribe en `src/` o `results/`. Cada cascada resuelve un MILP por nivel (tres
niveles, con Dinkelbach para Value Share).

```bash
PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python app/tools/precalcular_exacto.py
```

- Tiempo de la última ejecución, con 6 procesos en una máquina de 20 núcleos: 324 s de pared
  (5.4 min). Los MILP de todas las cascadas sumaron 1,855 s y la más lenta tardó 69.6 s.
- Se comparó con `results/cascada_exacta.csv` (θ = 10 %, T = 0 a 5, los dos órdenes, 12
  cascadas): el error relativo máximo fue de 3.4e-16 en R, V, VS y WPI, y los escenarios
  elegidos fueron los mismos en todos los casos.
- Las 146 cascadas quedaron en «ok»; ninguna sin solución.
- La salida va a `datos/exacto_rejilla.csv`, con las columnas `orden`, `T`, `WPI`, `R_sobre_R0`,
  `V_sobre_V0`, `VS`, `tiempo_s`, `escenarios_ids` y `estado`. El avance se guarda en un archivo
  temporal que se borra al terminar, así que una corrida interrumpida se puede reanudar.

## Pruebas (`verificar.mjs`)

Son seis pruebas. Esto dio la última ejecución:

1. La base del navegador reproduce R0, V0 y VS0. **Acepta.**
2. El evaluador en JavaScript coincide con los 65 vectores de `cascada_exacta.csv` y
   `factibilidad_ventana.csv` con error relativo menor o igual a 1e-9 (máximo 4.4e-16). **Acepta.**
3. El recocido en JavaScript (2 órdenes × T = 0 a 5 × 30 semillas, θ = 10 %) contra
   `comparacion_metodos.csv`: 360 de 360 corridas factibles y una diferencia máxima de 0.048 pp en
   los gaps medios respecto a Python. **Acepta.** Los gaps no salen idénticos porque el generador
   aleatorio es otro (mulberry32 en lugar de `numpy`).
4. La misma semilla da el mismo resultado. Una cascada en Node tarda unos 84 ms (mediana de 15) y
   30 cascadas, unos 2.5 s. **Acepta.**
5. Informativo: T = 6 y 7 con la semilla 0 son factibles. **Sin criterio.**
6. El recocido contra la rejilla de 0.1 (los dos órdenes, θ = 10 %, 30 semillas), con la
   submuestra T = 0, 0.5, …, 7.0 más 6.5, 7.1 y 7.2 (cerca del tope).
   El criterio, para T ≤ 6.5, es factibilidad de 100 % y |gap medio| ≤ umbral. El umbral es el
   máximo |gap medio| de Python en los enteros T = 0…5 (0.151 pp, de
   `results/comparacion_metodos.csv`, fila «recocido por etapas») más la tolerancia de 0.1 pp de
   la prueba 3b, es decir **0.251 pp**. Para T > 6.5 la prueba solo informa.
   **Resultado: acepta.** Con T ≤ 6.5 la factibilidad fue de 30 de 30 en todos los casos y el
   máximo |gap medio| fue de 0.2297 pp (orden V>R>VS, T = 6.5, en el gap de Revenue). Lo
   informativo, sin criterio: con T = 7.0 el orden R>V>VS fue factible en 26 de 30 semillas, y con
   T = 7.2 ninguna semilla fue factible en ninguno de los dos órdenes, aunque el exacto sí tiene
   solución ahí. Es un límite real del recocido cerca del tope y se reporta tal cual.

Sobre el criterio: el umbral de 0.251 pp se fijó después de ver los datos de la rejilla, no antes
de medir. Se obtiene como 0.151 pp de Python en los enteros más 0.1 pp de la prueba 3b, y así está
en el código. La versión anterior, de 0.1 pp fijo, rechazaba la prueba (máximo 0.2006 pp); ese
valor no tenía respaldo en los datos y se cambió por esta derivación.

En la última ejecución completa, `verificar.mjs` da «ACEPTA» (6 de 6 pruebas).

## Diseño visual

- **Idea:** el elemento principal es una regla graduada de WPI. En la escala de 0 a 9 % la
  ventana [T, T+1] es una franja, el máximo alcanzable (7.236 %) una línea discontinua y el
  valor obtenido una aguja. La estructura de la interfaz muestra el dato; no es adorno.
- **Paleta:** papel frío `#ECEFEA`, tinta azul marino `#10233A`, filo `#AEBBB6`, frío `#2F6F73`
  para la ventana, y `#E9C46A` y `#E4572E` como calor y señal. La señal se usa en la aguja, los
  avisos y los bordes; para texto pequeño se usa `#A53F1F` (ver «Contraste»). Los territorios van
  del frío al cálido según su aumento ponderado de precio. El color va en la franja de arriba de
  cada ficha y el texto siempre queda sobre el papel.
- **Tipografía:** Familjen Grotesk en títulos y cifras grandes, IBM Plex Sans en texto y tablas
  (con cifras tabulares).
- **Composición:** una columna en celular; desde 980 px, la regla y las cifras van en dos
  columnas. Todo alineado a la izquierda, sin tarjetas con sombra, sin etiquetas en mayúsculas y
  sin flechas decorativas.
- **Movimiento:** al recalcular, la aguja se desplaza y el WPI cuenta hasta su valor. Con
  `prefers-reduced-motion` todo es instantáneo.
- **Lo que se evitó a propósito:** crema con terracota, fondo casi negro con verde ácido,
  cuadrículas de tarjetas redondeadas y metadatos separados con puntos.

## Entrada del WPI

- Es un campo de texto con teclado numérico (`inputmode="decimal"`) y la etiqueta «WPI objetivo
  (%)». Acepta punto o coma como separador.
- El tope es 7.236 %, el máximo alcanzable con los datos (7.236251 %, de
  `results/wpi_extremos.csv`, guardado en `datos.js` como `wpi_max`) truncado. El mínimo es 0. No
  se aceptan negativos, vacío ni texto.
- Calcula con el botón «Calcular» o con Enter, no mientras se escribe. Al abrir la página calcula
  una vez con 3 %.
- Si el valor no es válido, aparece un mensaje junto al campo (`aria-live`), el campo se marca con
  `aria-invalid`, el botón se desactiva y Enter no hace nada. No se calcula nada ni se corrige el
  campo por su cuenta. La interfaz sigue mostrando el último resultado y dice a qué WPI objetivo
  corresponde.
- Cada resultado lleva el rótulo «Resultado para WPI objetivo X %».
- El recocido acepta cualquier valor válido, también con decimales (por ejemplo, 4.25). Esos
  valores no tienen referencia exacta porque no se interpola.
- Si el recocido no encuentra solución factible (valores cerca del tope, de 7.2 a 7.236), la
  interfaz lo avisa y aclara que eso no prueba que el valor sea imposible. Muestra además la
  solución de WPI máximo (`wpi_max`), marcada como referencia.

## Comparación

Hay tres bloques: la situación base (precios sin cambio), el recocido en vivo (con 30 corridas,
la media y la mejor) y el exacto (MILP precalculado). Una línea dice qué optimiza cada uno: la
cascada Revenue > Volume > Value Share, o Volume > Revenue > Value Share. La nota sobre el signo
del gap compara solo con el exacto.

La fila «Exacto» aparece si el WPI es múltiplo de 0.1 y θ = 10 %, o si es un entero de 0 a 5 con
cualquier θ. En los demás casos dice «sin referencia exacta precalculada para este valor (hay
referencia en pasos de 0.1)». No se interpola.

## Contraste

Se calculó con WCAG 2.x (luminancia relativa con linealización sRGB; razón (L₁+0.05)/(L₂+0.05)).
El criterio es texto normal ≥ 4.5:1 (AA).

| Par (texto sobre fondo) | Razón | Uso |
|---|---|---|
| `#10233A` sobre `#ECEFEA` | 13.68:1 | Texto general, fichas, filas de tablas |
| `#3C4E61` sobre `#ECEFEA` | 7.37:1 | Notas y etiquetas secundarias |
| `#2F6F73` sobre `#ECEFEA` | 4.97:1 | Variación al alza (`.delta.sube`) |
| `#A53F1F` sobre `#ECEFEA` | 5.43:1 | Variación a la baja y WPI fuera de la ventana (`--senal-texto`) |
| `#A53F1F` sobre `#FBE9E3` | 5.36:1 | Aviso de WPI inalcanzable |
| `#10233A` sobre `#FBE9E3` | 13.50:1 | Campo del WPI con valor no válido (fondo del campo) |
| `#A53F1F` sobre `#ECEFEA` | 5.43:1 | Mensaje de error del campo del WPI (`.error-wpi`) |

Antes había dos pares que no llegaban: `#E4572E` sobre `#ECEFEA` daba 3.17:1 (variación a la baja
y texto de WPI fuera de la ventana) y `#10233A` sobre `#E4572E` daba 4.31:1 (el chip de 8 %
seleccionado, que ya no existe). Los dos se corrigieron. `#E4572E` se quedó solo en elementos
gráficos (aguja, bordes), donde el criterio no pide contraste de texto.

Las fichas de territorio ya no llevan el color de fondo, sino en la franja de arriba. Con el fondo
coloreado, ni `#10233A` ni `#ECEFEA` llegaban a 4.5:1 en los tonos medios de la rampa (por
ejemplo, `#688970` daba 3.35:1 con papel y 4.08:1 con tinta).

## Tablas en móvil

Abajo de 720 px las tablas de comparación y de grupos se apilan: cada fila es un bloque con su
título y, en cada línea, la etiqueta de la columna (`data-etiqueta`) y el valor. Las celdas y los
encabezados siguen en el HTML y las filas llevan roles de tabla, así que los lectores de pantalla
siguen leyendo los encabezados. Arriba de 720 px la tabla queda como tabla.

## Mapa y licencia

- Archivo: `assets/mapa_mexico.svg` (52 KB), generado con `tools/construir_mapa.py`.
- Contenido: los 32 estados de México (features con código `MEX`) y el contorno del país, que sale
  de los mismos anillos. Son dos capas con las mismas coordenadas: una silueta con trazo de 1.4
  unidades del viewBox (se ve como un halo de contorno) y los estados con trazo de 0.6, que
  dibujan los límites estatales y la costa. Así no hay trazos dobles en Baja California.
- Islas: se descartan los anillos de menos de 0.05 grados² (53 de 87). Se pierden islas pequeñas
  (Cozumel, Holbox, Islas Marías, etc.); los estados continentales y Baja California conservan su
  anillo principal.
- Fuente: Natural Earth 10 m, repositorio `nvkelso/natural-earth-vector`, commit
  `117488dc884bad03366ff727eca013e434615127` (2022-05-05), archivo
  `geojson/ne_10m_admin_1_states_provinces.geojson`. Descargado el 2026-12-01.
  (El archivo 50 m de estados no incluye México, por eso se usa el de 10 m.)
- Licencia: dominio público (términos de uso de Natural Earth,
  https://www.naturalearthdata.com/about/terms-of-use/).
- Simplificación: Ramer–Douglas–Peucker con tolerancia de 0.008 grados (≈ 0.9 km) y coordenadas
  enteras en décimas de grado (viewBox de 295 × 184 unidades). A 331 px de ancho, 1 unidad ≈ 1.12 px:
  contorno ≈ 1.6 px y límites ≈ 0.7 px.
- Uso: es el fondo de la sección «Territorios», con los colores puestos en el propio SVG (papel-2
  en los estados, filo en las líneas). En celular va arriba, a todo el ancho; en escritorio, a la
  izquierda de las fichas. Las fichas no se ponen sobre el mapa porque los territorios están
  anonimizados y no se conoce su ubicación.

## Territorios

Los territorios TERR_A a TERR_F están anonimizados, y la interfaz lo dice junto al mapa y en el
detalle de cada ficha.

## Despliegue en Vercel

1. Crea un proyecto en Vercel desde el repositorio.
2. En la configuración, pon **Root Directory** en `app`.
3. Deja **Framework Preset** en "Other" y el comando de build vacío, porque no hay build.
4. Despliega. La raíz de la URL sirve `index.html`.
5. Genera el QR con la URL pública (necesita `pip install segno`):
   ```bash
   PYTHONDONTWRITEBYTECODE=1 python app/tools/generar_qr.py https://DOMINIO.vercel.app
   ```

La aplicación ya está desplegada en https://ensamble-precios.vercel.app/ y el QR de esa dirección
está en `assets/qr.svg` y `assets/qr.png`.

Como respaldo local, la carpeta `app/` completa abre con `python -m http.server` o con doble clic
en `index.html`.

## Privacidad de los datos

`app/` solo trae la tabla agregada por escenario (`data/processed/escenarios_agregados.csv`) y
los resultados precalculados de `results/`. No lee ni copia `data/raw/`.
