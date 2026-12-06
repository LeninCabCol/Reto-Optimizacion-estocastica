/*
 * Modelo del portafolio: un escenario por grupo (22 grupos) y los indicadores de Revenue,
 * Volume, Value Share y WPI. Los datos salen de window.DATOS (app/datos/datos.js).
 *
 *   R(x)   = Σ_g R_{g,e_g}
 *   V(x)   = Σ_g V_{g,e_g}
 *   VS(x)  = R(x) / Σ_g RM_{g,e_g}
 *   WPI(x) = 100 · Σ_g num_{g,e_g} / R(x)
 *
 * Una solución es un arreglo de G índices globales de fila, uno por grupo y en el orden de los grupos.
 */
(function (global) {
  "use strict";

  const D = global.DATOS;
  const G = D.grupos.length;

  const R = [];
  const V = [];
  const N = [];
  const RM = [];
  const filas = [];          // filas[g] = índices globales de los escenarios del grupo g
  const indicePorId = [];   // indicePorId[g] = Map(id de escenario -> índice global)
  let desplazamiento = 0;

  for (const grupo of D.grupos) {
    const f = [];
    const mapa = new Map();
    for (let k = 0; k < grupo.ids.length; k++) {
      R.push(grupo.R[k]);
      V.push(grupo.V[k]);
      N.push(grupo.num[k]);
      RM.push(grupo.RM[k]);
      f.push(desplazamiento + k);
      mapa.set(grupo.ids[k], desplazamiento + k);
    }
    desplazamiento += grupo.ids.length;
    filas.push(f);
    indicePorId.push(mapa);
  }

  const R0 = D.base.R0;
  const V0 = D.base.V0;
  const VS0 = D.base.VS0;

  // Escenario base de cada grupo (sin cambio de precio); de ahí arranca el recocido
  function baseX() {
    return D.grupos.map((grupo, g) => filas[g][grupo.base]);
  }

  // Calcula desde cero los acumuladores (ΣR, ΣV, Σnum, ΣRM) de una solución
  function sumas(x) {
    let sR = 0;
    let sV = 0;
    let sN = 0;
    let sRM = 0;
    for (let g = 0; g < G; g++) {
      const i = x[g];
      sR += R[i];
      sV += V[i];
      sN += N[i];
      sRM += RM[i];
    }
    return { sR, sV, sN, sRM };
  }

  // Indicadores exactos del portafolio, con las mismas fórmulas de src/evaluate.py
  function evaluar(x) {
    const s = sumas(x);
    return {
      R: s.sR,
      V: s.sV,
      VS: s.sR / s.sRM,
      WPI: (100 * s.sN) / s.sR,
    };
  }

  // Distancia en pp a la ventana [T, T+1] (decisión D6)
  function distanciaVentana(wpi, T) {
    return Math.max(0, T - wpi, wpi - (T + 1));
  }

  // Pasa los IDs de escenario (uno por grupo) a índices globales
  function xDesdeIds(ids) {
    return ids.map((id, g) => {
      const i = indicePorId[g].get(id);
      if (i === undefined) {
        throw new Error(`El grupo ${g} no tiene el escenario ${id}`);
      }
      return i;
    });
  }

  // Pasa los índices globales a IDs de escenario
  function idsDesdeX(x) {
    const ids = new Array(G);
    for (let g = 0; g < G; g++) {
      ids[g] = D.grupos[g].ids[x[g] - filas[g][0]];
    }
    return ids;
  }

  global.Modelo = {
    G,
    R,
    V,
    N,
    RM,
    filas,
    R0,
    V0,
    VS0,
    baseX,
    sumas,
    evaluar,
    distanciaVentana,
    xDesdeIds,
    idsDesdeX,
  };
})(typeof window !== "undefined" ? window : globalThis);
