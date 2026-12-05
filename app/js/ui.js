/*
 * Interfaz: entrada del WPI objetivo con tope, cálculo del recocido en el navegador, regla de
 * WPI, comparación (situación base, recocido y exacto precalculado), fichas de territorios y
 * descarga del vector de escenarios.
 */
(function () {
  "use strict";

  const D = window.DATOS;
  const M = window.Modelo;
  const SA = window.SA;
  const LAM = D.lambda.valor;
  const ESCALA_MAX = 9;                              // la regla va de 0 a 9 %
  const MAXIMO_REAL = D.wpi_max.WPI;                 // máximo WPI alcanzable con los datos
  const TOPE = Math.floor(MAXIMO_REAL * 1000) / 1000; // 7.236, truncado (siempre por debajo del máximo)
  const T_INICIAL = 3;
  const THETA_REF = 10;                              // θ de la rejilla exacta precalculada
  const SEMILLAS_30 = Array.from({ length: 30 }, (_, i) => i);
  const MOVIMIENTO_REDUCIDO = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const NOMBRE_INDICADOR = { R: "Revenue", V: "Volume", VS: "Value Share" };

  // Rejilla exacta (theta 10 %, T = 0.0 a 7.2 en pasos de 0.1): filas como objetos
  const REJILLA = D.rejilla.filas.map((f) => Object.fromEntries(D.rejilla.cols.map((c, i) => [c, f[i]])));

  const estado = {
    T: T_INICIAL,        // último WPI objetivo calculado (siempre válido)
    orden: "R>V>VS",
    theta: 10,
    semilla: 0,
    modo: "una",
    una: null,           // resultado de una corrida
    corridas: null,      // resultados de 30 semillas
    token: 0,
    ocupado: false,
    territorio: null,
    listaVisible: false,
  };

  const $ = (id) => document.getElementById(id);
  const nf = (d) => new Intl.NumberFormat("es-MX", { minimumFractionDigits: d, maximumFractionDigits: d });
  const nfT = new Intl.NumberFormat("es-MX", { maximumFractionDigits: 3 });
  const nEntero = new Intl.NumberFormat("es-MX");
  const fmtT = (T) => nfT.format(T);
  const signo = (v, d) => (v > 0 ? "+" : v < 0 ? "−" : "") + nf(d).format(Math.abs(v));
  const pct = (ratio, d = 2) => signo((ratio - 1) * 100, d) + " %";
  const millones = (x) => nf(1).format(x / 1e6) + " M";

  const territorios = [...new Set(D.grupos.map((g) => g.territorio))].sort();

  // ---------------------------------------------------------------- Entrada del WPI
  const MSG_TOPE = `El máximo alcanzable con los datos es ${fmtT(TOPE)} %. Escribe un valor entre 0 y ${fmtT(TOPE)}.`;
  const MSG_FORMATO = `Escribe un número entre 0 y ${fmtT(TOPE)}, con punto o coma (por ejemplo, 4.2).`;

  // Devuelve { ok, valor } o { ok: false, motivo: "formato" | "tope" }. No corrige el valor.
  function parsearWpi(texto) {
    const s = String(texto).trim().replace(",", ".");
    if (!/^(\d+(\.\d*)?|\.\d+)$/.test(s)) return { ok: false, motivo: "formato" };
    const v = Number(s);
    if (!Number.isFinite(v)) return { ok: false, motivo: "formato" };
    if (v > TOPE) return { ok: false, motivo: "tope" };
    return { ok: true, valor: v };
  }

  // Valida el campo, muestra u oculta el mensaje y habilita o deshabilita el botón.
  function validarCampo() {
    const input = $("wpi");
    const r = parsearWpi(input.value);
    input.setAttribute("aria-invalid", r.ok ? "false" : "true");
    $("error-wpi").textContent = r.ok ? "" : (r.motivo === "tope" ? MSG_TOPE : MSG_FORMATO);
    $("btn-calcular").disabled = !r.ok;
    return r;
  }

  function campoInvalido() {
    return $("wpi").getAttribute("aria-invalid") === "true";
  }

  // ---------------------------------------------------------------- Referencias
  function esMultiploDeDecima(T) {
    return Math.abs(T * 10 - Math.round(T * 10)) < 1e-9;
  }

  // Referencia exacta del WPI T con la θ y el orden actuales. Nunca se interpola.
  function referenciaExacta(T) {
    if (estado.theta === THETA_REF && esMultiploDeDecima(T)) {
      const decimas = Math.round(T * 10);
      const fila = REJILLA.find((f) => f.orden === estado.orden && f.decimas === decimas);
      if (!fila) return null;
      if (fila.estado !== "ok") return { tipo: "sinSolucion" };
      return { tipo: "cascada", R: fila.R, V: fila.V, VS: fila.VS, WPI: fila.WPI, ids: fila.ids, cumple: true };
    }
    if (Number.isInteger(T) && T >= 0 && T <= 5) {
      const fila = D.exacta.find((e) => e.orden === estado.orden && e.theta_pct === estado.theta && e.T === T);
      return fila ? { tipo: "cascada", R: fila.R, V: fila.V, VS: fila.VS, WPI: fila.WPI, ids: fila.ids, cumple: fila.cumple } : null;
    }
    return null;
  }

  // Solución de WPI máximo (referencia cuando el recocido no encuentra solución factible).
  function referenciaMaximo(T, titulo, texto) {
    const x = M.xDesdeIds(D.wpi_max.ids);
    const v = M.evaluar(x);
    const dentro = v.WPI >= T - 1e-9 && v.WPI <= T + 1 + 1e-9;
    return {
      x, R: v.R, V: v.V, VS: v.VS, WPI: v.WPI, cumple: dentro, semilla: null,
      tiempo_ms: null, evaluaciones: null, ids: D.wpi_max.ids, referencia: true,
      aviso: { titulo, texto },
    };
  }

  // ---------------------------------------------------------------- Cálculo
  function resultadoDesdeCorrida(r) {
    if (!r.x) return null;
    return {
      x: r.x, R: r.R, V: r.V, VS: r.VS, WPI: r.WPI, cumple: r.cumple, semilla: r.semilla,
      tiempo_ms: r.tiempo_ms, evaluaciones: r.evaluaciones, aviso: null, ids: r.ids,
      referencia: false,
    };
  }

  function ejecutarUna() {
    const T = estado.T;
    const r = SA.cascada(T, estado.orden, estado.theta / 100, LAM, estado.semilla);
    const ok = resultadoDesdeCorrida(r);
    estado.una = ok || referenciaMaximo(T,
      "Sin solución factible en esta corrida",
      `Con la semilla ${estado.semilla} el recocido no encontró una solución factible para ${fmtT(T)} %. `
      + "Eso no prueba que el valor sea imposible. Se muestra la solución de WPI máximo, solo como referencia.");
  }

  function estadisticasCorridas(corridas) {
    const factibles = corridas.filter((c) => c.cumple);
    const ex = referenciaExacta(estado.T);
    const media = (a) => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : null);
    const st = { total: corridas.length, factibles: factibles.length, mejor: null, media: null, gapMedio: null, gapMejor: null };
    if (!factibles.length) return st;
    const mejor = factibles.reduce((b, c) => (c.VS > b.VS ? c : b));
    st.mejor = resultadoDesdeCorrida(mejor);
    st.media = {
      R: media(factibles.map((c) => c.R_sobre_R0)),
      V: media(factibles.map((c) => c.V_sobre_V0)),
      VS: media(factibles.map((c) => c.VS)),
      WPI: media(factibles.map((c) => c.WPI)),
    };
    if (ex && ex.tipo === "cascada") {
      const gapDe = (f) => ({
        R: (ex.R - f.R_sobre_R0) / ex.R,
        V: (ex.V - f.V_sobre_V0) / ex.V,
        VS: (ex.VS - f.VS) / ex.VS,
      });
      const gaps = factibles.map(gapDe);
      st.gapMedio = {
        R: media(gaps.map((g) => g.R)), V: media(gaps.map((g) => g.V)), VS: media(gaps.map((g) => g.VS)),
      };
      st.gapMejor = gapDe(mejor);
    }
    return st;
  }

  async function ejecutar30() {
    const mi = ++estado.token;
    estado.ocupado = true;
    estado.corridas = null;
    const T = estado.T;
    mostrarProgreso(0, 30);
    $("btn-30").disabled = true;
    const corridas = await SA.correrSemillas(T, estado.orden, estado.theta / 100, LAM, SEMILLAS_30,
      (r, i, n) => { if (mi === estado.token) mostrarProgreso(i, n); });
    if (mi !== estado.token) return;   // el usuario cambió un control durante la corrida
    estado.corridas = { lista: corridas, stats: estadisticasCorridas(corridas) };
    estado.ocupado = false;
    $("btn-30").disabled = false;
    ocultarProgreso();
    render();
  }

  // Cambio de un control que no es el WPI (orden, θ, semilla, modo): recalcula con el WPI vigente.
  function cambioControl() {
    estado.ocupado = false;
    ocultarProgreso();
    estado.territorio = null;
    $("detalle").hidden = true;
    estado.corridas = null;
    if (estado.modo === "una") {
      estado.una = null;
      ejecutarUna();
    } else {
      estado.una = null;
    }
    render();
  }

  // Calcula para un WPI objetivo válido (botón o Enter).
  function calcularCon(T) {
    estado.T = T;
    estado.corridas = null;
    estado.token++;
    estado.ocupado = false;
    ocultarProgreso();
    estado.territorio = null;
    $("detalle").hidden = true;
    ejecutarUna();
    render();
  }

  // ---------------------------------------------------------------- Render de controles
  function marcarOrden() {
    for (const b of $("orden").querySelectorAll("button")) {
      const on = b.dataset.orden === estado.orden;
      b.setAttribute("aria-checked", String(on));
      b.tabIndex = on ? 0 : -1;
    }
  }

  // Navegación con flechas para grupos de radio
  function navegarRadios(contenedor, elegir) {
    contenedor.addEventListener("keydown", (ev) => {
      if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(ev.key)) return;
      const botones = [...contenedor.querySelectorAll("[role=radio]")];
      const i = botones.indexOf(document.activeElement);
      if (i < 0) return;
      const paso = ev.key === "ArrowLeft" || ev.key === "ArrowUp" ? -1 : 1;
      const j = (i + paso + botones.length) % botones.length;
      botones[j].focus();
      elegir(botones[j]);
      ev.preventDefault();
    });
  }

  // ---------------------------------------------------------------- Regla
  function construirTics() {
    const cont = $("tics");
    for (let k = 0; k <= ESCALA_MAX; k++) {
      const s = document.createElement("span");
      s.style.left = (k / ESCALA_MAX) * 100 + "%";
      s.textContent = String(k);
      cont.appendChild(s);
    }
    $("maximo").style.left = (MAXIMO_REAL / ESCALA_MAX) * 100 + "%";
  }

  function pintarRegla(T, wpi, fuera) {
    $("ventana").style.left = (T / ESCALA_MAX) * 100 + "%";
    $("ventana").style.width = (1 / ESCALA_MAX) * 100 + "%";
    const aguja = $("aguja");
    const regla = $("regla");
    if (wpi === null || wpi === undefined) {
      aguja.style.display = "none";
    } else {
      aguja.style.display = "";
      aguja.style.left = (Math.min(Math.max(wpi, 0), ESCALA_MAX) / ESCALA_MAX) * 100 + "%";
    }
    regla.classList.toggle("fuera", !!fuera);
    regla.setAttribute("aria-label",
      `Escala de WPI de 0 a ${ESCALA_MAX} por ciento. Ventana objetivo de ${fmtT(T)} a ${fmtT(T + 1)} por ciento. ` +
      (wpi === null || wpi === undefined ? "Sin valor obtenido." : `Valor obtenido ${nf(2).format(wpi)} por ciento.`));
  }

  // ---------------------------------------------------------------- Animación de número
  function animarTexto(el, texto, valor) {
    if (MOVIMIENTO_REDUCIDO || valor === null || valor === undefined || isNaN(valor)) {
      el.textContent = texto;
      return;
    }
    const inicio = performance.now();
    const duracion = 420;
    const previo = parseFloat(el.dataset.valor) || 0;
    el.dataset.valor = String(valor);
    function paso(t) {
      const u = Math.min(1, (t - inicio) / duracion);
      const e = 1 - Math.pow(1 - u, 3);
      el.textContent = u < 1 ? nf(2).format(previo + (valor - previo) * e) : texto;
      if (u < 1) requestAnimationFrame(paso);
    }
    requestAnimationFrame(paso);
  }

  // ---------------------------------------------------------------- Colores de territorios
  const FRIO = [47, 111, 115];
  const CALIDO = [233, 196, 106];
  const SENAL = [228, 87, 46];
  function mezcla(a, b, t) {
    return a.map((v, i) => Math.round(v + (b[i] - v) * t));
  }
  function rampa(t) {
    const u = Math.min(1, Math.max(0, t));
    return u < 0.5 ? mezcla(FRIO, CALIDO, u * 2) : mezcla(CALIDO, SENAL, (u - 0.5) * 2);
  }
  // WPI de cada territorio con los escenarios elegidos en x
  function wpiPorTerritorio(x) {
    const acum = {};
    for (const t of territorios) acum[t] = { num: 0, R: 0 };
    D.grupos.forEach((grupo, g) => {
      const k = x[g] - M.filas[g][0];
      acum[grupo.territorio].num += grupo.num[k];
      acum[grupo.territorio].R += grupo.R[k];
    });
    const out = {};
    for (const t of territorios) out[t] = (100 * acum[t].num) / acum[t].R;
    return out;
  }

  function pintarFichas(res) {
    const cont = $("fichas");
    cont.innerHTML = "";
    const wpis = res && res.x ? wpiPorTerritorio(res.x) : null;
    for (const t of territorios) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "ficha";
      b.dataset.terr = t;
      b.setAttribute("aria-pressed", String(estado.territorio === t));
      const nombre = document.createElement("span");
      nombre.className = "nombre";
      nombre.textContent = t;
      const valor = document.createElement("span");
      valor.className = "valor";
      if (wpis) {
        const w = wpis[t];
        // El color va en la franja superior de la ficha; el texto siempre sobre el papel (≥ 4.5:1).
        const c = rampa(w / MAXIMO_REAL);
        b.style.setProperty("--c", `rgb(${c.join(",")})`);
        valor.textContent = nf(2).format(w) + " %";
        b.setAttribute("aria-label", `${t}, WPI del territorio ${nf(2).format(w)} por ciento. Ver detalle.`);
      } else {
        valor.textContent = "–";
        b.setAttribute("aria-label", `${t}, sin resultado. Ver detalle.`);
      }
      b.append(nombre, valor);
      b.addEventListener("click", () => {
        estado.territorio = estado.territorio === t ? null : t;
        render();
        if (estado.territorio) $("detalle").focus({ preventScroll: false });
      });
      cont.appendChild(b);
    }
  }

  // Filas de grupos del territorio o de todos (mismas columnas)
  function filaGrupo(g, x) {
    const grupo = D.grupos[g];
    const k = x[g] - M.filas[g][0];
    const esBase = grupo.es_base[k];
    const wpiG = (100 * grupo.num[k]) / grupo.R[k];
    const dR = grupo.R[k] / grupo.R0_g - 1;
    const dV = grupo.V[k] / grupo.V0_g - 1;
    return {
      g, territorio: grupo.territorio, categoria: grupo.categoria, escenario: grupo.ids[k],
      esBase, wpiG, dR, dV,
    };
  }

  // Celdas de un grupo con etiquetas para la vista apilada (móvil). Las columnas siguen en el DOM.
  function celdasGrupo(f) {
    return `<td role="cell" data-etiqueta="Escenario">${f.escenario}${f.esBase ? ' <span class="procedencia">sin cambio de precio</span>' : ""}</td>`
      + `<td role="cell" class="num" data-etiqueta="WPI del grupo">${nf(2).format(f.wpiG)} %</td>`
      + `<td role="cell" class="num" data-etiqueta="Revenue frente a base">${signo(f.dR * 100, 2)} %</td>`
      + `<td role="cell" class="num" data-etiqueta="Volume frente a base">${signo(f.dV * 100, 2)} %</td>`;
  }

  function pintarDetalle(res) {
    const sec = $("detalle");
    if (!estado.territorio || !res || !res.x) {
      sec.hidden = true;
      sec.innerHTML = "";
      return;
    }
    const t = estado.territorio;
    const wpis = wpiPorTerritorio(res.x);
    const filas = D.grupos.map((_, g) => filaGrupo(g, res.x)).filter((f) => f.territorio === t);
    const cats = filas.map((f) => f.categoria).join(", ");
    sec.hidden = false;
    sec.innerHTML = "";
    const cerrar = document.createElement("button");
    cerrar.type = "button";
    cerrar.className = "cerrar";
    cerrar.textContent = "Cerrar";
    cerrar.addEventListener("click", () => {
      estado.territorio = null;
      render();
      $("fichas").querySelector("[aria-pressed=true]")?.focus?.();
    });
    const h = document.createElement("h3");
    h.textContent = `${t}: WPI del territorio ${nf(2).format(wpis[t])} %`;
    const p = document.createElement("p");
    p.textContent = `Categorías: ${cats}. El territorio no tiene ubicación en esta demostración.`;
    sec.append(cerrar, h, p, tablaGrupos(filas));
  }

  function tablaGrupos(filas) {
    const wrap = document.createElement("div");
    wrap.className = "tabla-wrap";
    const tabla = document.createElement("table");
    tabla.className = "tabla tabla-apilable";
    tabla.setAttribute("role", "table");
    tabla.innerHTML = `<thead><tr role="row"><th scope="col" role="columnheader">Categoría</th><th scope="col" role="columnheader">Escenario</th>`
      + `<th scope="col" role="columnheader" class="num">WPI del grupo</th><th scope="col" role="columnheader" class="num">Revenue frente a base</th>`
      + `<th scope="col" role="columnheader" class="num">Volume frente a base</th></tr></thead>`;
    const tb = document.createElement("tbody");
    for (const f of filas) {
      const tr = document.createElement("tr");
      tr.setAttribute("role", "row");
      tr.innerHTML = `<td role="rowheader" class="titulo">${f.categoria}</td>` + celdasGrupo(f);
      tb.appendChild(tr);
    }
    tabla.appendChild(tb);
    wrap.appendChild(tabla);
    return wrap;
  }

  function pintarLista(res) {
    const tb = $("tabla-grupos").querySelector("tbody");
    tb.innerHTML = "";
    if (!res || !res.x) return;
    for (let g = 0; g < D.grupos.length; g++) {
      const f = filaGrupo(g, res.x);
      const tr = document.createElement("tr");
      tr.setAttribute("role", "row");
      tr.innerHTML = `<td role="rowheader" class="titulo">Grupo ${g}</td>`
        + `<td role="cell" data-etiqueta="Territorio">${f.territorio}</td>`
        + `<td role="cell" data-etiqueta="Categoría">${f.categoria}</td>`
        + `<td role="cell" data-etiqueta="Escenario">${f.escenario}${f.esBase ? ' <span class="procedencia">sin cambio de precio</span>' : ""}</td>`
        + `<td role="cell" class="num" data-etiqueta="WPI del grupo">${nf(2).format(f.wpiG)} %</td>`
        + `<td role="cell" class="num" data-etiqueta="Revenue frente a base">${signo(f.dR * 100, 2)} %</td>`
        + `<td role="cell" class="num" data-etiqueta="Volume frente a base">${signo(f.dV * 100, 2)} %</td>`;
      tb.appendChild(tr);
    }
  }

  // ---------------------------------------------------------------- Comparación
  function celdaValores(R, V, VS, WPI) {
    return {
      R: `${millones(R)} <span class="procedencia">${pct(R / M.R0)}</span>`,
      V: `${millones(V)} UC <span class="procedencia">${pct(V / M.V0)}</span>`,
      VS: `${nf(4).format(VS)} <span class="procedencia">${pct(VS / M.VS0)}</span>`,
      WPI: `${nf(2).format(WPI)} %`,
    };
  }

  const SIN_VALOR = { R: "–", V: "–", VS: "–", WPI: "–" };

  function filaTabla(nombre, nota, valores) {
    const tr = document.createElement("tr");
    tr.setAttribute("role", "row");
    tr.innerHTML = `<td role="rowheader" class="titulo">${nombre}<span class="procedencia">${nota}</span></td>`
      + `<td role="cell" class="num" data-etiqueta="Revenue">${valores.R}</td>`
      + `<td role="cell" class="num" data-etiqueta="Volume">${valores.V}</td>`
      + `<td role="cell" class="num" data-etiqueta="VS">${valores.VS}</td>`
      + `<td role="cell" class="num" data-etiqueta="WPI">${valores.WPI}</td>`;
    return tr;
  }

  function pintarComparacion(res) {
    const tb = $("tabla-comp").querySelector("tbody");
    tb.innerHTML = "";
    const T = estado.T;
    const ex = referenciaExacta(T);
    $("que-optimiza").textContent = `Recocido y exacto optimizan lo mismo, en cascada: primero `
      + `${NOMBRE_INDICADOR[estado.orden[0]]}, luego ${NOMBRE_INDICADOR[estado.orden[2]]} `
      + `(sin perder más de ${nf(0).format(estado.theta)} % de la distancia a la situación base) y por último Value Share. `
      + `Ventana de WPI [${fmtT(T)}, ${fmtT(T + 1)}] %.`;

    tb.appendChild(filaTabla("Situación base", "precios actuales, sin cambio", celdaValores(M.R0, M.V0, M.VS0, 0)));

    // Recocido en vivo
    if (estado.modo === "treinta" && estado.corridas) {
      const st = estado.corridas.stats;
      if (st.factibles > 0) {
        const m = st.media;
        const gapTxt = st.gapMedio
          ? `gap medio frente al exacto: R ${nf(3).format(st.gapMedio.R * 100)} %, V ${nf(3).format(st.gapMedio.V * 100)} %, VS ${nf(3).format(st.gapMedio.VS * 100)} %`
          : "sin exacto de referencia para comparar";
        tb.appendChild(filaTabla("Recocido, media de 30 semillas", `${st.factibles} de ${st.total} factibles · en vivo · ${gapTxt}`, {
          R: `${millones(m.R * M.R0)} <span class="procedencia">${pct(m.R)}</span>`,
          V: `${millones(m.V * M.V0)} UC <span class="procedencia">${pct(m.V)}</span>`,
          VS: `${nf(4).format(m.VS)} <span class="procedencia">${pct(m.VS / M.VS0)}</span>`,
          WPI: `${nf(2).format(m.WPI)} %`,
        }));
        const mj = st.mejor;
        const gapMj = st.gapMejor
          ? `gap frente al exacto: R ${nf(3).format(st.gapMejor.R * 100)} %, VS ${nf(3).format(st.gapMejor.VS * 100)} %`
          : "";
        tb.appendChild(filaTabla("Recocido, mejor de 30", `semilla ${mj.semilla} · en vivo · ${gapMj}`,
          celdaValores(mj.R, mj.V, mj.VS, mj.WPI)));
      } else {
        tb.appendChild(filaTabla("Recocido, 30 semillas", "ninguna corrida factible", SIN_VALOR));
      }
    } else if (estado.modo === "treinta") {
      tb.appendChild(filaTabla("Recocido, 30 semillas", "pulsa «Correr las 30 semillas» para verlo", SIN_VALOR));
    } else if (estado.una && !estado.una.referencia) {
      const u = estado.una;
      tb.appendChild(filaTabla("Recocido en vivo", `semilla ${u.semilla} · ${nf(1).format(u.tiempo_ms)} ms`,
        celdaValores(u.R, u.V, u.VS, u.WPI)));
    } else {
      tb.appendChild(filaTabla("Recocido en vivo", "sin solución factible con esta corrida", SIN_VALOR));
    }

    // Exacto (precalculado)
    if (!ex) {
      tb.appendChild(filaTabla("Exacto", "sin referencia exacta precalculada para este valor (hay referencia en pasos de 0.1)", SIN_VALOR));
    } else if (ex.tipo === "sinSolucion") {
      tb.appendChild(filaTabla("Exacto", "MILP sin solución factible para este valor, precalculado", SIN_VALOR));
    } else {
      tb.appendChild(filaTabla("Exacto", `cascada exacta (MILP), orden ${estado.orden}, θ ${estado.theta} %, precalculado`,
        celdaValores(ex.R * M.R0, ex.V * M.V0, ex.VS, ex.WPI)));
    }
  }

  // ---------------------------------------------------------------- Progreso
  function mostrarProgreso(i, n) {
    $("progreso").hidden = false;
    $("barra-avance").style.width = (100 * i) / n + "%";
    $("progreso-texto").textContent = i < n
      ? `Semillas terminadas: ${i} de ${n}. Cada semilla es una cascada completa.`
      : `Listo: ${n} semillas.`;
  }

  function ocultarProgreso() {
    $("progreso").hidden = true;
  }

  // ---------------------------------------------------------------- Render principal
  // Resultado activo. En modo de 30 semillas, si ninguna es factible, la referencia de WPI máximo.
  function resultadoActivo() {
    if (estado.modo === "treinta") {
      if (!estado.corridas) return null;
      if (estado.corridas.stats.mejor) return estado.corridas.stats.mejor;
      return referenciaMaximo(estado.T,
        "Ninguna corrida factible en las 30 semillas",
        `Ninguna de las 30 semillas encontró una solución factible para ${fmtT(estado.T)} %. `
        + "Eso no prueba que el valor sea imposible. Se muestra la solución de WPI máximo, solo como referencia.");
    }
    return estado.una;
  }

  // Rótulo y nota del campo: el resultado mostrado siempre dice a qué WPI corresponde.
  function actualizarEntrada() {
    const T = estado.T;
    const res = resultadoActivo();
    $("rotulo").textContent = res && res.referencia
      ? `Referencia para WPI objetivo ${fmtT(T)} %`
      : `Resultado para WPI objetivo ${fmtT(T)} %`;
    const nota = $("nota-entrada");
    const invalido = campoInvalido();
    nota.hidden = !invalido;
    nota.textContent = invalido
      ? `El campo tiene un valor no válido. Se sigue mostrando el último resultado, para WPI objetivo ${fmtT(T)} %.`
      : "";
  }

  function render() {
    const T = estado.T;
    const res = resultadoActivo();
    marcarOrden();
    actualizarEntrada();
    $("btn-30").hidden = estado.modo !== "treinta";
    $("btn-30").disabled = estado.ocupado;

    // Aviso de corrida sin solución factible (con la referencia de WPI máximo)
    const avisoEl = $("aviso");
    if (res && res.referencia) {
      avisoEl.hidden = false;
      avisoEl.innerHTML = "";
      const t = document.createElement("strong");
      t.textContent = res.aviso.titulo;
      const s = document.createElement("span");
      s.textContent = res.aviso.texto;
      avisoEl.append(t, s);
    } else {
      avisoEl.hidden = true;
      avisoEl.innerHTML = "";
    }

    if (!res) {
      pintarRegla(T, null, false);
      renderTarjetas(null);
      $("wpi-valor").textContent = "–";
      $("wpi-valor").dataset.valor = "";
      $("wpi-estado").textContent = estado.modo === "treinta" ? "Elige 30 corridas y corre las semillas." : "";
      $("wpi-estado").classList.remove("fuera");
      $("meta").textContent = "";
      $("btn-csv").disabled = true;
      pintarFichas(null);
      pintarDetalle(null);
      pintarLista(null);
      pintarComparacion(null);
      $("honestidad").textContent = "";
      $("procedencia").textContent = pieProcedencia();
      return;
    }

    // Resultado con valor
    const dentro = res.WPI >= T - 1e-9 && res.WPI <= T + 1 + 1e-9;
    const fuera = !dentro || res.referencia;
    pintarRegla(T, res.WPI, fuera);
    animarTexto($("wpi-valor"), nf(2).format(res.WPI), res.WPI);
    const estadoTxt = res.referencia
      ? "Referencia: solución de WPI máximo, no es una corrida del recocido"
      : dentro ? `Dentro de la ventana [${fmtT(T)}, ${fmtT(T + 1)}]`
        : `Fuera de la ventana por ${nf(3).format(M.distanciaVentana(res.WPI, T))} pp`;
    $("wpi-estado").textContent = estadoTxt;
    $("wpi-estado").classList.toggle("fuera", fuera);
    renderTarjetas(res);

    const meta = [];
    if (estado.modo === "una") {
      meta.push(`Semilla ${estado.semilla}`);
      if (res.tiempo_ms !== null) meta.push(`${nf(0).format(res.tiempo_ms)} ms en este navegador`);
      if (res.evaluaciones) meta.push(`${nEntero.format(res.evaluaciones)} evaluaciones`);
    } else if (estado.corridas) {
      meta.push(`Mejor de ${estado.corridas.stats.total} semillas (0 a 29), con ${estado.corridas.stats.factibles} factibles`);
    }
    if (res.referencia) meta.push("referencia, no recocido");
    $("meta").textContent = meta.join(" · ");
    $("btn-csv").disabled = !!res.referencia;

    pintarComparacion(res);
    pintarFichas(res);
    pintarDetalle(res);
    pintarLista(res);
    $("honestidad").textContent = textoHonesto(res);
    $("procedencia").textContent = pieProcedencia();
  }

  function renderTarjetas(res) {
    const cifras = {
      R: res ? { valor: millones(res.R), delta: pct(res.R / M.R0), signo: res.R / M.R0 - 1 } : null,
      V: res ? { valor: millones(res.V) + " UC", delta: pct(res.V / M.V0), signo: res.V / M.V0 - 1 } : null,
      VS: res ? { valor: nf(4).format(res.VS), delta: pct(res.VS / M.VS0), signo: res.VS / M.VS0 - 1 } : null,
    };
    for (const k of ["R", "V", "VS"]) {
      const el = document.querySelector(`#cifra-${k.toLowerCase()} .num`);
      const dl = document.querySelector(`#cifra-${k.toLowerCase()} .delta`);
      const c = cifras[k];
      if (!c) {
        el.textContent = "–";
        dl.textContent = "";
        dl.className = "delta";
        continue;
      }
      el.textContent = c.valor;
      dl.textContent = c.delta + " frente a base";
      dl.className = "delta " + (c.signo < 0 ? "baja" : "sube");
    }
  }

  // Frase honesta sobre la solución mostrada: el Volume puede bajar y el Value Share casi no varía.
  function textoHonesto(res) {
    if (!res || res.referencia) return "";
    const dV = res.V / M.V0 - 1;
    const dVS = res.VS / M.VS0 - 1;
    const vs = Math.abs(dVS) < 0.005
      ? "casi no cambia"
      : `${dVS > 0 ? "sube" : "baja"} ${nf(2).format(Math.abs(dVS) * 100)} %`;
    return `En esta solución el Volume ${dV < 0 ? "baja" : "sube"} ${nf(2).format(Math.abs(dV) * 100)} % frente a la `
      + `situación base y el Value Share ${vs}.`;
  }

  function pieProcedencia() {
    return `Recocido: en este navegador, con la semilla que se indica. Exacto: precalculado con MILP `
      + `(app/datos, pasos de 0.1 % de WPI con θ = 10 %; enteros de 0 a 5 con cualquier θ). `
      + `λ = ${nf(6).format(LAM)} (calibrado; multiplicador ${D.lambda.multiplicador}). Datos: escenarios_agregados.csv.`;
  }

  // ---------------------------------------------------------------- Descarga
  function descargarCsv() {
    const res = resultadoActivo();
    if (!res || !res.ids || res.referencia) return;
    const lineas = ["g,territorio,categoria,escenario"];
    D.grupos.forEach((grupo, g) => {
      lineas.push(`${g},${grupo.territorio},${grupo.categoria},${res.ids[g]}`);
    });
    const blob = new Blob([lineas.join("\n") + "\n"], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `vector_escenarios_T${String(estado.T).replace(".", "_")}_${estado.orden.replace(/>/g, "_")}.csv`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  // ---------------------------------------------------------------- Arranque
  function leerSemilla() {
    const v = Math.floor(Number($("semilla").value));
    if (!Number.isFinite(v) || v < 0 || v > 99999) {
      $("semilla").value = "0";
      return 0;
    }
    return v;
  }

  function enlazar() {
    $("formulario").addEventListener("submit", (ev) => {
      ev.preventDefault();
      const r = validarCampo();
      if (!r.ok) return;              // inválido: no se calcula ni se corrige el valor
      calcularCon(r.valor);
    });
    $("wpi").addEventListener("input", () => {
      validarCampo();
      actualizarEntrada();
    });

    for (const b of $("orden").querySelectorAll("button")) {
      b.addEventListener("click", () => {
        estado.orden = b.dataset.orden;
        estado.token++;
        cambioControl();
      });
    }
    navegarRadios($("orden"), (b) => {
      estado.orden = b.dataset.orden;
      estado.token++;
      cambioControl();
    });

    $("theta").addEventListener("change", (ev) => {
      estado.theta = Number(ev.target.value);
      estado.token++;
      cambioControl();
    });
    $("semilla").addEventListener("change", () => {
      estado.semilla = leerSemilla();
      estado.token++;
      cambioControl();
    });
    for (const r of document.querySelectorAll('input[name="modo"]')) {
      r.addEventListener("change", () => {
        estado.modo = r.value;
        estado.token++;
        cambioControl();
      });
    }
    $("btn-30").addEventListener("click", () => {
      ejecutar30().then(() => {});
    });
    $("btn-lista").addEventListener("click", () => {
      estado.listaVisible = !estado.listaVisible;
      $("lista-wrap").hidden = !estado.listaVisible;
      $("btn-lista").setAttribute("aria-expanded", String(estado.listaVisible));
      $("btn-lista").textContent = estado.listaVisible ? "Ocultar la lista de grupos" : "Ver los 22 grupos en lista";
    });
    $("btn-csv").addEventListener("click", descargarCsv);
  }

  function iniciar() {
    $("tope-txt").textContent = fmtT(TOPE);
    $("maximo-txt").textContent = fmtT(TOPE);
    $("escala-max").textContent = fmtT(TOPE);
    $("procedencia").textContent = pieProcedencia();
    construirTics();
    enlazar();
    estado.semilla = leerSemilla();
    validarCampo();
    marcarOrden();
    calcularCon(T_INICIAL);
  }

  // Export mínimo para depuración desde la consola
  window.Interfaz = { estado, referenciaExacta, parsearWpi, pieProcedencia };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", iniciar);
  } else {
    iniciar();
  }
})();
