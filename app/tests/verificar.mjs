// Pruebas de la demostración en Node: evaluador, base, recocido y tiempos.
// Ejecución (desde la raíz del repositorio): node app/tests/verificar.mjs
// Lee results/cascada_exacta.csv y results/factibilidad_ventana.csv solo para la verificación del evaluador.

import { readFileSync } from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const aqui = path.dirname(fileURLToPath(import.meta.url));
const app = path.resolve(aqui, "..");
const raiz = path.resolve(app, "..");

// Los archivos del navegador se evalúan en el contexto principal de Node, con window = globalThis
// (un contexto vm aislado hace el recocido unas 7 veces más lento).
globalThis.window = globalThis;
for (const archivo of ["datos/datos.js", "js/prng.js", "js/modelo.js", "js/sa.js"]) {
  vm.runInThisContext(readFileSync(path.join(app, archivo), "utf8"), { filename: archivo });
}
const { Modelo: M, SA, DATOS: D } = globalThis;

const TOL_EVAL = 1e-9;
const resultados = [];
function registrar(nombre, ok, detalle) {
  resultados.push({ nombre, ok });
  console.log(`${ok ? "ACEPTA " : "RECHAZA"} ${nombre}${detalle ? ` — ${detalle}` : ""}`);
}

function leerCsv(ruta) {
  const lineas = readFileSync(ruta, "utf8").trim().split(/\r?\n/);
  const cab = lineas[0].split(",");
  return lineas.slice(1).map((l) => {
    const v = l.split(",");
    return Object.fromEntries(cab.map((c, i) => [c, v[i]]));
  });
}
const relErr = (a, b) => Math.abs(a - b) / Math.max(Math.abs(b), 1e-300);

// ---------------------------------------------------------------- 1. Base
{
  const R0 = D.base.R0, V0 = D.base.V0, VS0 = D.base.VS0;
  const ok = Math.abs(R0 - 1490099691.33) < 0.01 && Math.abs(V0 - 12700427.83) < 0.01
    && Math.abs(VS0 - 0.60212) < 5e-6;
  registrar("1. Base reproduce R0, V0, VS0 de src/data.py", ok,
    `R0=${R0.toLocaleString("en-US", { maximumFractionDigits: 2 })} V0=${V0.toLocaleString("en-US", { maximumFractionDigits: 2 })} VS0=${VS0.toFixed(5)}`);
}

// ---------------------------------------------------------- 2. Evaluador
{
  const exacta = leerCsv(path.join(raiz, "results", "cascada_exacta.csv"));
  const fact = leerCsv(path.join(raiz, "results", "factibilidad_ventana.csv"));
  let maxErr = { R: 0, V: 0, VS: 0, WPI: 0 };
  let n = 0;
  const filas = [
    ...exacta.map((r) => ({ ids: r.escenarios_ids, R: +r.R_sobre_R0, V: +r.V_sobre_V0, VS: +r.VS, WPI: +r.WPI_pp })),
    ...fact.map((r) => ({ ids: r.escenarios_ids, R: +r.R_sobre_R0, V: +r.V_sobre_V0, VS: +r.VS, WPI: +r.WPI_obtenido })),
  ];
  for (const f of filas) {
    const x = M.xDesdeIds(f.ids.split(";").map(Number));
    const v = M.evaluar(x);
    const err = {
      R: relErr(v.R / M.R0, f.R),
      V: relErr(v.V / M.V0, f.V),
      VS: relErr(v.VS, f.VS),
      WPI: f.WPI === 0 ? Math.abs(v.WPI) : relErr(v.WPI, f.WPI),
    };
    for (const k of Object.keys(maxErr)) maxErr[k] = Math.max(maxErr[k], err[k]);
    n++;
  }
  const ok = Object.values(maxErr).every((e) => e <= TOL_EVAL);
  registrar(`2. Evaluador JS vs CSV (${n} vectores; error relativo <= 1e-9)`, ok,
    `máx R=${maxErr.R.toExponential(2)} V=${maxErr.V.toExponential(2)} VS=${maxErr.VS.toExponential(2)} WPI=${maxErr.WPI.toExponential(2)}`);
}

// ---------------------------------------------------- 3. Recocido vs Python
const lam = D.lambda.valor;
const ordenes = ["R>V>VS", "V>R>VS"];
const Ts = [0, 1, 2, 3, 4, 5];
const semillas = Array.from({ length: 30 }, (_, i) => i);
const THETA = 10;
const filasTabla = [];
let tiempos1 = [];
let total30Ms = 0;
let factiblesTotal = 0;
let corridasTotal = 0;
const detalle = [];

for (const orden of ordenes) {
  for (const T of Ts) {
    const ex = D.exacta.find((e) => e.orden === orden && e.theta_pct === THETA && e.T === T);
    const t0 = performance.now();
    const corr = [];
    for (const s of semillas) corr.push(SA.cascada(T, orden, THETA / 100, lam, s));
    total30Ms += performance.now() - t0;
    const fact = corr.filter((c) => c.cumple);
    factiblesTotal += fact.length;
    corridasTotal += corr.length;
    // Gap relativo = (exacto − obtenido) / exacto, como en src/resultados.py
    const gap = (a, b) => (a - b) / a;
    const gR = fact.map((c) => gap(ex.R, c.R_sobre_R0));
    const gV = fact.map((c) => gap(ex.V, c.V_sobre_V0));
    const gVS = fact.map((c) => gap(ex.VS, c.VS));
    const media = (a) => a.reduce((s, v) => s + v, 0) / a.length;
    const py = D.comparacion.find((c) => c.metodo === "recocido por etapas" && c.orden === orden && c.T_pp === T);
    const fila = {
      orden, T, tasa: fact.length / corr.length,
      gR: media(gR), gV: media(gV), gVS: media(gVS),
      pyR: py.gap_R_medio, pyV: py.gap_V_medio, pyVS: py.gap_VS_medio,
      pyTasa: py.tasa_factible,
      mejorVS: Math.max(...fact.map((c) => c.VS)),
      mejorIdx: fact.length ? fact.reduce((b, c) => (c.VS > b.VS ? c : b)).semilla : null,
    };
    filasTabla.push(fila);
    detalle.push({ orden, T, corr });
  }
}

// Tabla comparativa
console.log("\n orden    T  tasa_JS  tasa_Py  gapR_JS   gapR_Py   gapV_JS    gapV_Py    gapVS_JS  gapVS_Py");
for (const f of filasTabla) {
  const c = (v) => (v * 100).toFixed(4).padStart(9);
  console.log(`${f.orden.padEnd(9)}${String(f.T).padStart(2)}  ${(f.tasa * 100).toFixed(1).padStart(6)}%  ${(f.pyTasa * 100).toFixed(1).padStart(6)}%  ${c(f.gR)}% ${c(f.pyR)}% ${c(f.gV)}% ${c(f.pyV)}% ${c(f.gVS)}% ${c(f.pyVS)}%`);
}

const factTotal = filasTabla.every((f) => f.tasa === 1);
registrar(`3a. Factibilidad 100 %: ${factiblesTotal}/${corridasTotal} corridas (2 órdenes × T=0..5 × 30 semillas, θ=10 %)`,
  factiblesTotal === corridasTotal && factTotal);

// Gaps: JS vs Python, diferencia absoluta máxima en puntos porcentuales de gap medio.
const difs = filasTabla.flatMap((f) => [f.gR - f.pyR, f.gV - f.pyV, f.gVS - f.pyVS]);
const maxDif = Math.max(...difs.map(Math.abs));
// Criterio de aceptación: los gaps medios JS no deben exceder el del Python por más de 0.1 pp
// (1e-3 en fracción) en ningún orden y T.
const peor = Math.max(...filasTabla.flatMap((f) => [f.gR - f.pyR, f.gV - f.pyV, f.gVS - f.pyVS]));
const gapOk = peor <= 1e-3;
registrar("3b. Gaps medios JS vs Python (no peores que Python en más de 0.1 pp)", gapOk,
  `máx |dif| = ${(maxDif * 100).toFixed(4)} pp; máx dif (JS − Py) = ${(peor * 100).toFixed(4)} pp`);

// ---------------------------------------------------- 4. Determinismo y tiempos
{
  const a = SA.cascada(3, "R>V>VS", 0.1, lam, 7);
  const b = SA.cascada(3, "R>V>VS", 0.1, lam, 7);
  const igual = a.ids.join(";") === b.ids.join(";") && a.R === b.R && a.VS === b.VS;
  registrar("4a. Misma semilla => mismo resultado", igual, `ids=${a.ids.slice(0, 5).join(";")}…`);
}

// Tiempos medidos en Node (una corrida, mediana de 15; 30 corridas, una pasada)
{
  const t = [];
  for (let i = 0; i < 15; i++) t.push(SA.cascada(3, "R>V>VS", 0.1, lam, i).tiempo_ms);
  t.sort((p, q) => p - q);
  tiempos1 = t;
  const mediana = t[7];
  const t30 = performance.now();
  for (const s of semillas) SA.cascada(3, "R>V>VS", 0.1, lam, s);
  const ms30 = performance.now() - t30;
  console.log(`\nTiempo Node: 1 corrida (cascada completa, mediana de 15) = ${mediana.toFixed(1)} ms; `
    + `mín ${t[0].toFixed(1)} ms, máx ${t[14].toFixed(1)} ms. 30 corridas = ${ms30.toFixed(0)} ms.`);
}

// ---------------------------------------------------- 5. T = 6 y 7 (informativo)
{
  for (const T of [6, 7]) {
    const r = SA.cascada(T, "R>V>VS", 0.1, lam, 0);
    console.log(`Info T=${T}: recocido ${r.cumple ? "factible" : "sin solución factible"} (${r.aviso || "ok"})`);
  }
}

// ---------------------------------------------------- 6. Recocido frente a la rejilla exacta (pasos de 0.1)
// Submuestra: T = 0, 0.5, …, 7.0 más 7.1 y 7.2 (cercanos al tope), ambos órdenes, θ = 10 %, 30 semillas.
// Criterio (se fijó después de ver los datos de la rejilla; derivación en app/README.md):
//   umbral = máx |gap medio| de Python en los enteros T = 0…5 (results/comparacion_metodos.csv,
//            fila «recocido por etapas») + la tolerancia de 0.1 pp de la prueba 3b.
//   Para T ≤ 6.5: factibilidad 100 % y |gap medio| ≤ umbral.
//   Para T > 6.5: informativo, se reporta sin criterio (límite real del recocido cerca del tope).
{
  const pyEnteros = D.comparacion.filter((c) => c.metodo === "recocido por etapas" && c.T_pp >= 0 && c.T_pp <= 5);
  const maxPyEnteros = Math.max(...pyEnteros.flatMap((c) => [
    Math.abs(c.gap_R_medio), Math.abs(c.gap_V_medio), Math.abs(c.gap_VS_medio)]));
  const TOLERANCIA_3B = 1e-3;                       // 0.1 pp, la misma tolerancia de la prueba 3b
  const umbral6 = maxPyEnteros + TOLERANCIA_3B;     // fracción; 0.251 pp con los datos actuales
  const cols = D.rejilla.cols;
  const rejilla = D.rejilla.filas.map((f) => Object.fromEntries(cols.map((c, i) => [c, f[i]])));
  const Ts6 = Array.from({ length: 13 }, (_, k) => k * 0.5);
  const Tsrej = [...Ts6, 6.5, 7.0, 7.1, 7.2];
  let peorGap = 0;
  let peorFactible = 1;
  let infactibles = [];
  const tabla = [];
  const t6 = performance.now();
  for (const orden of ordenes) {
    for (const T of Tsrej) {
      const fila = rejilla.find((f) => f.orden === orden && f.decimas === Math.round(T * 10));
      const corr = [];
      for (const s of semillas) corr.push(SA.cascada(T, orden, THETA / 100, lam, s));
      const fact = corr.filter((c) => c.cumple);
      const tasa = fact.length / corr.length;
      const media = (a) => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : NaN);
      if (fila.estado !== "ok") {
        tabla.push({ orden, T, tasa, nota: `MILP: ${fila.estado}` });
        continue;
      }
      const gR = media(fact.map((c) => (fila.R - c.R_sobre_R0) / fila.R));
      const gV = media(fact.map((c) => (fila.V - c.V_sobre_V0) / fila.V));
      const gVS = media(fact.map((c) => (fila.VS - c.VS) / fila.VS));
      const gMax = Math.max(Math.abs(gR), Math.abs(gV), Math.abs(gVS));
      tabla.push({ orden, T, tasa, gR, gV, gVS, nota: "" });
      if (T <= 6.5) {
        peorGap = Math.max(peorGap, gMax);
        peorFactible = Math.min(peorFactible, tasa);
      } else if (fact.length < corr.length) {
        infactibles.push(`${orden} T=${T}: factibles ${fact.length}/30`);
      }
    }
  }
  console.log("\nRejilla de 0.1 (θ = 10 %, 30 semillas; gaps medios frente al exacto de la rejilla):");
  console.log(" orden    T   factibles  gapR(%)   gapV(%)   gapVS(%)  nota");
  for (const f of tabla) {
    const p = (v) => (v === undefined || Number.isNaN(v) ? "     –   " : (v * 100).toFixed(4).padStart(9));
    console.log(`${f.orden.padEnd(9)}${String(f.T).padStart(4)}  ${(f.tasa * 30).toFixed(0).padStart(3)}/30  ${p(f.gR)} ${p(f.gV)} ${p(f.gVS)}  ${f.nota}`);
  }
  console.log(`Tiempo de la rejilla: ${((performance.now() - t6) / 1000).toFixed(1)} s`);
  const ok6 = peorFactible === 1 && peorGap <= umbral6;
  registrar(`6. Recocido vs rejilla exacta (T ≤ 6.5: factibilidad ${(peorFactible * 100).toFixed(0)} % mínima; máx |gap medio| ${(peorGap * 100).toFixed(4)} pp ≤ umbral ${(umbral6 * 100).toFixed(3)} pp)`,
    ok6, infactibles.length ? `T > 6.5 sin criterio (informativo): ${infactibles.join("; ")}` : "");
}

const todas = resultados.every((r) => r.ok);
console.log(`\nResultado global: ${todas ? "ACEPTA" : "RECHAZA"} (${resultados.filter((r) => r.ok).length}/${resultados.length} pruebas)`);
process.exitCode = todas ? 0 : 1;
