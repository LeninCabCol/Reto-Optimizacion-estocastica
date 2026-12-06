/*
 * Generador de números pseudoaleatorios con semilla (mulberry32). Con la misma semilla sale
 * la misma secuencia, y por eso cada corrida del recocido se puede repetir.
 */
(function (global) {
  "use strict";

  function crearPRNG(semilla) {
    let s = semilla >>> 0;

    function siguiente() {
      s = (s + 0x6d2b79f5) >>> 0;
      let t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }

    // Entero uniforme en {0, ..., n-1}
    function entero(n) {
      return Math.floor(siguiente() * n);
    }

    return { siguiente, entero };
  }

  global.PRNG = { crearPRNG };
})(typeof window !== "undefined" ? window : globalThis);
