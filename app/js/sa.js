/*
 * Recocido simulado por etapas, traducido a JavaScript desde src/sa.py.
 *
 * La cascada tiene tres etapas. Cada una es una búsqueda de recocido que arranca del mejor
 * resultado factible de la anterior:
 *   Etapa 1: maximizar el primer indicador.
 *   Etapa 2: maximizar el segundo indicador con el primero ≥ a_tol.
 *   Etapa 3: maximizar Value Share con los dos anteriores ≥ sus umbrales.
 * Umbral: a_tol = a* − θ·|a* − a₀|.
 *
 * Las restricciones entran con penalización continua: Z = f − λ·d, con d en puntos porcentuales.
 * Se devuelve la mejor solución factible que se visitó (d ≤ 1e-9), nunca una infactible.
 *
 * Los parámetros son los de src/sa.py: 100,000 iteraciones por etapa; T₀ por bisección para
 * 80 % de aceptación; enfriamiento geométrico hasta 1e-3·T₀; las sumas se recalculan cada 5,000.
 */
(function (global) {
  "use strict";

  const M = global.Modelo;
  const P = global.PRNG;

  const ITER_POR_ETAPA = 100000;
  const RAZON_T_FINAL = 1e-3;
  const PROB_ACEPTACION_INICIAL = 0.8;
  const N_ESTADOS_CALIBRACION = 200;
  const N_MOV_POR_ESTADO = 100;
  const RECALCULO_CADA = 5000;
  const TOL_FACTIBLE_PP = 1e-9;

  const ORDENES = {
    "R>V>VS": ["R", "V", "VS"],
    "V>R>VS": ["V", "R", "VS"],
  };

  // Funciones de Math guardadas en constantes para que el bucle principal las llame más rápido
  const EXP = Math.exp;
  const MAX = Math.max;
  const ABS = Math.abs;
  const FLOOR = Math.floor;

  function objetivo(ind, sR, sV, sRM) {
    if (ind === "R") return sR / M.R0;
    if (ind === "V") return sV / M.V0;
    return (sR / sRM) / M.VS0;
  }

  // d en pp: cuánto se viola la ventana de WPI y los umbrales.
  // thr: lista de [indicador, tol], con indicador "R" o "V". No crea objetos dentro del bucle.
  function violacion(T, sR, sV, sN, thr) {
    const W = (100 * sN) / sR;
    let d = MAX(0, T - W, W - (T + 1));
    for (let i = 0; i < thr.length; i++) {
      const u = thr[i];
      if (u[0] === "R") d += MAX(0, ((u[1] - sR) / M.R0) * 100);
      else d += MAX(0, ((u[1] - sV) / M.V0) * 100);
    }
    return d;
  }

  // Una etapa de recocido: maximiza Z = f(x) − λ·d(x) a partir de x0
  function recocido(T, ind, thr, x0, lam, temp0, rng) {
    const Mit = ITER_POR_ETAPA;
    const G = M.G;
    const filas = M.filas;
    const Rv = M.R;
    const Vv = M.V;
    const Nv = M.N;
    const RMv = M.RM;

    // Los números aleatorios se generan antes: grupo, uniforme del escenario y uniforme de aceptación
    const gs = new Int32Array(Mit);
    const us = new Float64Array(Mit);
    const ua = new Float64Array(Mit);
    for (let k = 0; k < Mit; k++) gs[k] = rng.entero(G);
    for (let k = 0; k < Mit; k++) us[k] = rng.siguiente();
    for (let k = 0; k < Mit; k++) ua[k] = rng.siguiente();

    const x = Array.from(x0);
    let sR = 0;
    let sV = 0;
    let sN = 0;
    let sRM = 0;
    {
      const s = M.sumas(x);
      sR = s.sR; sV = s.sV; sN = s.sN; sRM = s.sRM;
    }
    let d = violacion(T, sR, sV, sN, thr);
    let f = objetivo(ind, sR, sV, sRM);
    let Z = f - lam * d;

    let mejorX = null;
    let mejorF = -Infinity;
    if (d <= TOL_FACTIBLE_PP) {
      mejorX = x.slice();
      mejorF = f;
    }

    const alfa = Math.pow(RAZON_T_FINAL, 1 / Mit);
    let temp = temp0;
    for (let k = 0; k < Mit; k++) {
      const g = gs[k];
      const fila = filas[g];
      const iOld = x[g];
      const j = fila[FLOOR(us[k] * fila.length)];
      if (j !== iOld) {
        const nR = sR - Rv[iOld] + Rv[j];
        const nV = sV - Vv[iOld] + Vv[j];
        const nN = sN - Nv[iOld] + Nv[j];
        const nRM = sRM - RMv[iOld] + RMv[j];
        const nd = violacion(T, nR, nV, nN, thr);
        const nf = objetivo(ind, nR, nV, nRM);
        const nZ = nf - lam * nd;
        const delta = nZ - Z;
        if (delta >= 0 || ua[k] < EXP(delta / temp)) {
          x[g] = j;
          sR = nR; sV = nV; sN = nN; sRM = nRM;
          Z = nZ;
          d = nd;
          f = nf;
          if (d <= TOL_FACTIBLE_PP && f > mejorF) {
            mejorF = f;
            mejorX = x.slice();
          }
        }
      }
      temp *= alfa;
      if ((k + 1) % RECALCULO_CADA === 0) {
        const s = M.sumas(x);
        sR = s.sR; sV = s.sV; sN = s.sN; sRM = s.sRM;
        d = violacion(T, sR, sV, sN, thr);
        f = objetivo(ind, sR, sV, sRM);
        Z = f - lam * d;
      }
    }
    return { mejorX, mejorF, xFinal: x, dFinal: d };
  }

  // Busca la T₀ con la que se aceptan cerca de 80 % de los movimientos aleatorios (bisección sobre log10 T₀)
  function temperaturaInicial(T, ind, thr, lam, rng) {
    const filas = M.filas;
    const G = M.G;
    const deltas = [];
    for (let e = 0; e < N_ESTADOS_CALIBRACION; e++) {
      const x = new Array(G);
      for (let g = 0; g < G; g++) x[g] = filas[g][rng.entero(filas[g].length)];
      let s = M.sumas(x);
      const Z0 = objetivo(ind, s.sR, s.sV, s.sRM) - lam * violacion(T, s.sR, s.sV, s.sN, thr);
      for (let m = 0; m < N_MOV_POR_ESTADO; m++) {
        const g = rng.entero(G);
        const iOld = x[g];
        const j = filas[g][rng.entero(filas[g].length)];
        if (j === iOld) continue;
        const nR = s.sR - M.R[iOld] + M.R[j];
        const nV = s.sV - M.V[iOld] + M.V[j];
        const nN = s.sN - M.N[iOld] + M.N[j];
        const nRM = s.sRM - M.RM[iOld] + M.RM[j];
        const Z1 = objetivo(ind, nR, nV, nRM) - lam * violacion(T, nR, nV, nN, thr);
        deltas.push(Z1 - Z0);
      }
    }

    function aceptacion(t) {
      let suma = 0;
      for (const dl of deltas) {
        suma += dl >= 0 ? 1 : Math.exp(dl / t);
      }
      return suma / deltas.length;
    }

    let lo = -10;
    let hi = 2;
    for (let it = 0; it < 80; it++) {
      const mid = 0.5 * (lo + hi);
      if (aceptacion(Math.pow(10, mid)) < PROB_ACEPTACION_INICIAL) lo = mid;
      else hi = mid;
    }
    return Math.pow(10, 0.5 * (lo + hi));
  }

  function umbral(valorOptimo, valorBase, theta) {
    return valorOptimo - theta * Math.abs(valorOptimo - valorBase);
  }

  function resultadoDesdeX(T, nombreOrden, theta, x, evals, tiempoMs, umbrales, semilla) {
    const v = M.evaluar(x);
    const d = M.distanciaVentana(v.WPI, T);
    let cumpleUmbrales = true;
    for (const [ind, tol] of umbrales) {
      if (ind === "R") cumpleUmbrales = cumpleUmbrales && v.R >= tol - 1e-9 * M.R0;
      else cumpleUmbrales = cumpleUmbrales && v.V >= tol - 1e-9 * M.V0;
    }
    return {
      orden: nombreOrden,
      theta_pct: 100 * theta,
      T,
      semilla,
      WPI: v.WPI,
      R: v.R,
      V: v.V,
      VS: v.VS,
      R_sobre_R0: v.R / M.R0,
      V_sobre_V0: v.V / M.V0,
      d_ventana_pp: d,
      cumple: d <= TOL_FACTIBLE_PP && cumpleUmbrales,
      evaluaciones: evals,
      tiempo_ms: tiempoMs,
      x,
      ids: M.idsDesdeX(x),
      aviso: "",
    };
  }

  function fallo(T, nombreOrden, theta, motivo, evals, tiempoMs, semilla) {
    return {
      orden: nombreOrden,
      theta_pct: 100 * theta,
      T,
      semilla,
      WPI: null,
      R: null,
      V: null,
      VS: null,
      R_sobre_R0: null,
      V_sobre_V0: null,
      d_ventana_pp: null,
      cumple: false,
      evaluaciones: evals,
      tiempo_ms: tiempoMs,
      x: null,
      ids: null,
      aviso: motivo,
    };
  }

  // Cascada completa para un orden, un T, un θ y una semilla
  function cascada(T, nombreOrden, theta, lam, semilla) {
    const t0 = performance.now();
    const rng = P.crearPRNG(semilla);
    const [a, b] = ORDENES[nombreOrden];
    const base = { R: M.R0, V: M.V0 };
    let evals = 0;

    // Etapa 1
    let T0 = temperaturaInicial(T, a, [], lam, rng);
    evals += N_ESTADOS_CALIBRACION * N_MOV_POR_ESTADO;
    const r1 = recocido(T, a, [], M.baseX(), lam, T0, rng);
    evals += ITER_POR_ETAPA;
    if (r1.mejorX === null) {
      return fallo(T, nombreOrden, theta, "etapa 1 sin solución factible", evals, performance.now() - t0, semilla);
    }
    const s1 = M.sumas(r1.mejorX);
    const aStar = a === "R" ? s1.sR : s1.sV;
    const aTol = umbral(aStar, base[a], theta);

    // Etapa 2
    const thr2 = [[a, aTol]];
    T0 = temperaturaInicial(T, b, thr2, lam, rng);
    evals += N_ESTADOS_CALIBRACION * N_MOV_POR_ESTADO;
    const r2 = recocido(T, b, thr2, r1.mejorX, lam, T0, rng);
    evals += ITER_POR_ETAPA;
    if (r2.mejorX === null) {
      return fallo(T, nombreOrden, theta, "etapa 2 sin solución factible", evals, performance.now() - t0, semilla);
    }
    const s2 = M.sumas(r2.mejorX);
    const bStar = b === "R" ? s2.sR : s2.sV;
    const bTol = umbral(bStar, base[b], theta);

    // Etapa 3
    const thr3 = [[a, aTol], [b, bTol]];
    T0 = temperaturaInicial(T, "VS", thr3, lam, rng);
    evals += N_ESTADOS_CALIBRACION * N_MOV_POR_ESTADO;
    const r3 = recocido(T, "VS", thr3, r2.mejorX, lam, T0, rng);
    evals += ITER_POR_ETAPA;
    if (r3.mejorX === null) {
      return fallo(T, nombreOrden, theta, "etapa 3 sin solución factible", evals, performance.now() - t0, semilla);
    }
    return resultadoDesdeX(T, nombreOrden, theta, r3.mejorX, evals, performance.now() - t0, thr3, semilla);
  }

  // Corre varias semillas y cede el hilo entre una y otra para que se vea el avance.
  // onProgreso(resultado, indice, total) se llama al terminar cada semilla.
  async function correrSemillas(T, nombreOrden, theta, lam, semillas, onProgreso) {
    const salida = [];
    for (let i = 0; i < semillas.length; i++) {
      const r = cascada(T, nombreOrden, theta, lam, semillas[i]);
      salida.push(r);
      if (onProgreso) onProgreso(r, i + 1, semillas.length);
      await new Promise((resolver) => setTimeout(resolver, 0));
    }
    return salida;
  }

  global.SA = {
    ITER_POR_ETAPA,
    RAZON_T_FINAL,
    PROB_ACEPTACION_INICIAL,
    N_ESTADOS_CALIBRACION,
    N_MOV_POR_ESTADO,
    RECALCULO_CADA,
    TOL_FACTIBLE_PP,
    ORDENES,
    cascada,
    correrSemillas,
  };
})(typeof window !== "undefined" ? window : globalThis);
