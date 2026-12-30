/* hpcqc gui, Explore view: look at finished experiments in two ways.
 *   One method: pick it under "method"; "all metrics" draws one small chart per logged metric against the step,
 *     one colour per run (seed), so you see how every metric behaves for that method.
 *   Compare methods: "all methods"; colour by method (by experiment · method when several experiments are ticked).
 *     x can also be a category (method, experiment, ...): with "per run" data that puts the final values of every
 *     method side by side, a dot per run and a bar at the median.
 * Several metrics on x or y give one chart per (x, y) pair (small multiples, each on its own scale; never two units on
 * one axis). Ticking experiments plots them at once; the choices are remembered in the browser. A right click on an
 * experiment opens its menu (app.js: folderMenu).
 * Data: POST /api/explore (hpcqc/analysis/explore.py), built from the run JSONs; every control redraws immediately. */
"use strict";
(function () {
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];
  const PAL = {  // the first 7 as in the other graphs, then the colours farthest from all before (OKLab), grey last
    light: ["#2a6fdb", "#e8710a", "#1a9e77", "#c2398a", "#7a5af8", "#8c6d1f", "#0e8fa6", "#4b0096", "#78000f", "#ff00ff", "#c396d2", "#0f4b00",
      "#0000f0", "#a5b400", "#3cb4ff", "#c32d00", "#870078", "#0f7800", "#ff5ab4", "#b400e1", "#004b96", "#ff004b", "#c369ff", "#a57887",
      "#00b400", "#784ba5", "#6900e1", "#2dc3b4", "#c3a578", "#694b0f", "#5a3c69", "#5c6470"],
    dark: ["#5b9bff", "#ff9a45", "#3cc79a", "#e46aaf", "#a08bff", "#c9a24a", "#33b8cf", "#c3ff00", "#ffd2ff", "#c300f0", "#69ffff", "#f00f00",
      "#4b9600", "#00e100", "#ffe196", "#b4695a", "#ff96ff", "#ff4bff", "#00ffa5", "#009687", "#a5c3ff", "#b4d24b", "#8778a5", "#f0a5b4",
      "#e100a5", "#875aff", "#ff695a", "#87874b", "#a5d2b4", "#b45ac3", "#87b400", "#9aa3ad"],
  };
  const KEY = "hpcqc-explore";
  const ALL_METRICS = ["m_r", "m_err", "E", "m_p_opt", "m_feas", "m_leak", "dE", "dH_rel", "s_chosen", "sel_margin", "score_top",
    "n_params", "cnots", "metric_rank", "redundant", "dla_dim", "budget", "budget_sel_share", "wall_s",
    "final_quality", "target_budget", "target_step", "final_budget", "final_n_params", "final_cnots", "dla_final", "steps"];

  const GROWS = new Set(["budget", "step", "cnots", "n_params", "n_layers", "wall_s"]);  // these only grow during a run

  const isDark = () => document.documentElement.dataset.theme === "dark";
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const fmt = (v) => (window.fmtNum ? window.fmtNum(v) : String(v));
  const post = async (p, body) => {
    const r = await fetch(p, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const j = await r.json(); if (j && j.error) throw new Error(j.error); return j;
  };

  const X = {
    dirs: [], sel: new Set(), open: new Set(), data: null, level: "steps", method: "",
    xs: ["budget"], ys: ["m_r"], color: "method", size: 3,
    lines: true, median: false, logx: false, logy: false, filter: "", hidden: new Set(), panels: [], zoom: {},
  };
  window.EXPLORE = X;

  /* ------------------------------------------------------------ remembered settings */
  const SAVED = ["level", "method", "xs", "ys", "color", "size", "lines", "median", "logx", "logy", "filter"];
  function save() {
    const keep = { sel: [...X.sel], open: [...X.open] };
    for (const f of SAVED) keep[f] = X[f];
    try { localStorage.setItem(KEY, JSON.stringify(keep)); } catch (e) { /* private mode: not remembered */ }
  }
  function restore() {
    let k = null;
    try { k = JSON.parse(localStorage.getItem(KEY) || "null"); } catch (e) { k = null; }
    if (k) {
      for (const f of SAVED) if (k[f] !== undefined) X[f] = k[f];
      X.sel = new Set(k.sel || []); X.open = new Set(k.open || []);
    }
    $("#x-level").value = X.level; $("#x-filter").value = X.filter; $("#x-size").value = X.size;
    for (const f of ["logx", "logy", "lines", "median"]) $("#x-" + f).checked = !!X[f];
  }

  /* ------------------------------------------------------------ data */
  const table = () => (X.data ? X.data[X.level] : null);
  const colMeta = (k) => (table()?.cols || []).find((c) => c.key === k);
  const numCols = () => (table()?.cols || []).filter((c) => c.kind === "num" && c.n > 0);
  const catCols = () => (table()?.cols || []).filter((c) => c.kind === "cat" && c.n > 0 && c.n <= 60);
  const label = (k) => colMeta(k)?.label || k;
  const isCat = (k) => colMeta(k)?.kind === "cat";
  const distinct = (k) => { const T = table(); return T && T.data[k] ? [...new Set(T.data[k].filter((v) => v !== "" && v !== null))] : []; };

  function rowFilter() {
    const T = table(); if (!T) return () => true;
    const conds = X.filter.split(";").map((s) => s.trim()).filter(Boolean).map((s) => {
      const m = s.match(/^([\w.]+)\s*(=|~|>|<)\s*(.*)$/); if (!m) return null;
      return { k: m[1], op: m[2], v: m[3] };
    }).filter(Boolean);
    if (X.method) conds.push({ k: "method", op: "=", v: X.method });
    return (i) => conds.every(({ k, op, v }) => {
      const col = T.data[k] ?? T.data["m_" + k]; if (!col) return true;
      const x = col[i];
      if (op === "=") return v.split(",").map((s) => s.trim()).includes(String(x));
      if (op === "~") return String(x).toLowerCase().includes(v.toLowerCase());
      if (op === ">") return x !== null && +x > +v;
      if (op === "<") return x !== null && +x < +v;
      return true;
    });
  }

  /* colours: one per value of "colour by", the same in every chart of the view */
  let SLOT = {};  // value -> number of its colour
  function colourMap() {
    const T = table(), ok = rowFilter(), gv = X.color && T.data[X.color] ? T.data[X.color] : null;
    if (!gv) return null;
    const keys = [...new Set(gv.filter((_, i) => ok(i)).map((v) => v || "(none)"))].sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
    const pal = PAL[isDark() ? "dark" : "light"], map = {};
    // a queue of colours: a value that is switched off gives its colour back. Whoever is shown and has none, or only one
    // of the later colours, takes the first free one; the others keep theirs
    const on = keys.filter((k) => !X.hidden.has(k)), slot = {}, FIRST = 7;
    for (const k of on) if (k in SLOT) slot[k] = SLOT[k];
    const used = new Set(Object.values(slot));
    let n = 0;
    for (const k of on) {
      while (used.has(n)) n++;
      const has = slot[k];
      if (has === undefined || (has >= FIRST && n < FIRST) || (has >= pal.length && n < pal.length)) { used.delete(has); used.add(n); slot[k] = n; }
    }
    SLOT = slot;
    keys.forEach((k) => { map[k] = k in slot && slot[k] < pal.length ? pal[slot[k]] : css("--ink-3"); });
    return { keys, map, overflow: on.length > pal.length, col: gv };
  }

  function points(xk, yk, cm) {
    const T = table(), ok = rowFilter(), run = T.data.run_id || [], step = T.data.step || [], out = [];
    const xs = T.data[xk], ys = T.data[yk], cat = isCat(xk), pal0 = PAL[isDark() ? "dark" : "light"][0];
    if (!xs || !ys) return out;
    for (let i = 0; i < T.n; i++) {
      if (!ok(i)) continue;
      const x = xs[i], y = ys[i];
      if (x === null || x === "" || y === null || (!cat && X.logx && x <= 0) || (X.logy && y <= 0)) continue;
      const g = cm ? (cm.col[i] || "(none)") : "";
      if (cm && X.hidden.has(g)) continue;
      out.push({ i, x, y, g, col: cm ? cm.map[g] : pal0, run: run[i], step: step[i], xk, yk });
    }
    return out;
  }

  /* ------------------------------------------------------------ axes */
  function niceStep(span, n) {
    const raw = span / Math.max(n, 1), p = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / p;
    return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p;
  }
  function ticks(lo, hi, log, n = 5, int = false) {
    if (log) {
      const out = [], a = Math.floor(lo), b = Math.ceil(hi), every = Math.max(1, Math.ceil((b - a) / n));
      for (let e = a; e <= b; e += every) if (e >= lo - 1e-9 && e <= hi + 1e-9) out.push(e);
      return out.length >= 2 ? out : [lo, hi];
    }
    if (hi === lo) return [lo];
    let st = niceStep(hi - lo, n); if (int) st = Math.max(1, Math.round(st));
    const out = [];
    for (let v = Math.ceil(lo / st) * st; v <= hi + st * 1e-9; v += st) out.push(+v.toPrecision(12));
    return out;
  }
  const tv = (v, log) => (log ? Math.log10(v) : v);
  const tl = (v, log) => (log ? fmt(Math.pow(10, v)) : fmt(v));
  function extent(vals) {
    let lo = Infinity, hi = -Infinity;
    for (const v of vals) { if (v < lo) lo = v; if (v > hi) hi = v; }
    if (!isFinite(lo)) return [0, 1];
    if (hi === lo) { const d = Math.abs(lo) * 0.05 || 0.5; return [lo - d, hi + d]; }
    const pad = (hi - lo) * 0.04; return [lo - pad, hi + pad];
  }
  const median = (a) => { const b = [...a].sort((u, v) => u - v), n = b.length; return n ? (b[Math.floor((n - 1) / 2)] + b[Math.ceil((n - 1) / 2)]) / 2 : NaN; };

  /* ------------------------------------------------------------ one chart */
  function drawPanel(pn, big) {
    const cv = pn.canvas, dpr = window.devicePixelRatio || 1, W = cv.parentElement.clientWidth;
    const H = big ? Math.max(400, Math.min(640, Math.round(W * 0.52))) : Math.max(230, Math.min(320, Math.round(W * 0.62)));
    cv.width = W * dpr; cv.height = H * dpr; cv.style.width = W + "px"; cv.style.height = H + "px";
    const c = cv.getContext("2d"); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, W, H);
    c.font = (big ? "11.5px " : "10.5px ") + css("--sans");
    const P = pn.pts; pn.proj = [];
    if (!P.length) { c.fillStyle = css("--ink-3"); c.textAlign = "center"; c.fillText("no data for this pair (or all filtered out)", W / 2, H / 2); return; }
    const cat = isCat(pn.xk), cats = cat ? [...new Set(P.map((p) => p.x))].sort((a, b) => String(a).localeCompare(String(b), undefined, { numeric: true })) : null;
    const xNum = (p) => (cat ? cats.indexOf(p.x) : tv(p.x, X.logx));
    const L = big ? 64 : 54, R = 14, T = 10, B = cat ? Math.min(110, 18 + 6 * Math.max(...cats.map((v) => String(v).length))) : (big ? 44 : 36);
    const z = X.zoom[zoomKey(pn)];
    const [x0, x1] = cat ? [-0.6, cats.length - 0.4] : z ? z.x : extent(P.map(xNum)), [y0, y1] = z ? z.y : extent(P.map((p) => tv(p.y, X.logy)));
    pn.view = { x0, x1, y0, y1, L, R, T, B, W, H, cat };
    const inside = (u, v) => u >= L - 1 && u <= W - R + 1 && v >= T - 1 && v <= H - B + 1;
    const sx = (v) => L + ((v - x0) / (x1 - x0)) * (W - L - R), sy = (v) => H - B - ((v - y0) / (y1 - y0)) * (H - T - B);
    c.strokeStyle = css("--grid"); c.fillStyle = css("--ink-2"); c.lineWidth = 1;
    if (cat) {
      c.save(); c.textAlign = "right"; c.textBaseline = "middle";
      cats.forEach((v, k) => { const u = sx(k); c.save(); c.translate(u, H - B + 6); c.rotate(-Math.PI / 4); c.fillText(String(v), 0, 0); c.restore(); });
      c.restore();
    } else {
      const xint = !X.logx && x1 - x0 > 4 && P.every((p) => Number.isInteger(p.x));
      c.textAlign = "center"; c.textBaseline = "top";
      for (const t of ticks(x0, x1, X.logx, big ? 7 : 5, xint)) { const u = sx(t); c.beginPath(); c.moveTo(u, T); c.lineTo(u, H - B); c.stroke(); c.fillText(tl(t, X.logx), u, H - B + 4); }
    }
    c.textAlign = "right"; c.textBaseline = "middle";
    for (const t of ticks(y0, y1, X.logy, big ? 6 : 4)) { const v = sy(t); c.beginPath(); c.moveTo(L, v); c.lineTo(W - R, v); c.stroke(); c.fillText(tl(t, X.logy), L - 5, v); }
    c.strokeStyle = css("--axis"); c.strokeRect(L, T, W - L - R, H - T - B);
    if (big) {
      c.fillStyle = css("--ink"); c.textAlign = "center"; c.textBaseline = "alphabetic";
      if (!cat) c.fillText(label(pn.xk) + (X.logx ? "  (log)" : ""), L + (W - L - R) / 2, H - 6);
      c.save(); c.translate(13, T + (H - T - B) / 2); c.rotate(-Math.PI / 2); c.fillText(label(pn.yk) + (X.logy ? "  (log)" : ""), 0, 0); c.restore();
    }
    const groups = [...new Set(P.map((p) => p.g))];
    c.save(); c.beginPath(); c.rect(L, T, W - L - R, H - T - B); c.clip();  // after a zoom nothing is drawn outside
    if (cat) {  // strip plot: one column per category, colours side by side, a bar at each median
      const ng = groups.length, w = Math.min(0.8, 0.25 * ng) / Math.max(ng, 1);
      groups.forEach((g, gi) => {
        for (const [k, v] of cats.entries()) {
          const a = P.filter((p) => p.g === g && p.x === v); if (!a.length) continue;
          const off = (gi - (ng - 1) / 2) * w;
          a.forEach((p, j) => {
            const u = sx(k + off + (a.length > 1 ? ((j % 7) / 6 - 0.5) * w * 0.6 : 0)), y = sy(tv(p.y, X.logy));
            c.globalAlpha = 0.8; c.fillStyle = p.col; c.beginPath(); c.arc(u, y, X.size, 0, 7); c.fill(); if (inside(u, y)) pn.proj.push({ p, u, v: y });
          });
          c.globalAlpha = 1; c.strokeStyle = a[0].col; c.lineWidth = 2.5;
          const m = sy(tv(median(a.map((p) => p.y)), X.logy)), u0 = sx(k + off - w * 0.4), u1 = sx(k + off + w * 0.4);
          c.beginPath(); c.moveTo(u0, m); c.lineTo(u1, m); c.stroke();
        }
      });
      c.restore();
      return;
    }
    const px = (p) => [sx(xNum(p)), sy(tv(p.y, X.logy))];
    if (X.lines && X.level === "steps" && !X.median) {
      const by = new Map();
      for (const p of P) { if (!by.has(p.run)) by.set(p.run, []); by.get(p.run).push(p); }
      c.lineWidth = 1.2; c.globalAlpha = 0.55;
      for (const a of by.values()) {
        if (a.length < 2) continue;
        a.sort((u, v) => (u.step ?? 0) - (v.step ?? 0));
        c.strokeStyle = a[0].col; c.beginPath();
        a.forEach((p, k) => { const [u, v] = px(p); k ? c.lineTo(u, v) : c.moveTo(u, v); });
        c.stroke();
      }
    }
    c.globalAlpha = X.median ? 0.2 : 0.85;
    for (const p of P) {
      const [u, v] = px(p);
      if (!inside(u, v)) continue;
      if (X.size) { c.fillStyle = p.col; c.beginPath(); c.arc(u, v, X.size, 0, 7); c.fill(); }  // size 0: no dots, only lines
      pn.proj.push({ p, u, v });
    }
    c.globalAlpha = 1;
    if (X.median) {  // median of y per colour; without an order in x: at each x when x takes few values, else in 30 bins
      c.lineWidth = 2.5;
      const Q = z ? P.filter((p) => xNum(p) >= x0 && xNum(p) <= x1) : P;  // the bins follow the zoom along x
      const nx = new Set(Q.map((p) => p.x)).size, nb = 30, bin = (v) => Math.min(nb - 1, Math.floor(((v - x0) / (x1 - x0)) * nb));
      for (const g of groups) {
        if (GROWS.has(pn.xk) && X.level === "steps") {  // every run counts at every place: with the last value that it had there
          const runs = new Map();
          for (const p of P) if (p.g === g) { if (!runs.has(p.run)) runs.set(p.run, []); runs.get(p.run).push([xNum(p), tv(p.y, X.logy)]); }
          const R = [...runs.values()].map((r) => r.sort((u, v) => u[0] - v[0])), end = Math.min(x1, Math.max(...R.map((r) => r[r.length - 1][0]))), at = R.map(() => 0);
          c.strokeStyle = P.find((p) => p.g === g).col; c.beginPath();
          let begun = false;
          for (let k = 0; k <= 240; k++) {
            const x = x0 + ((x1 - x0) * k) / 240;
            if (x > end + (x1 - x0) / 240) break;
            const ys = [];
            R.forEach((r, i) => { while (at[i] < r.length && r[at[i]][0] <= x) at[i]++; if (at[i]) ys.push(r[at[i] - 1][1]); });
            if (ys.length * 2 < R.length) continue;  // fewer than half of the runs have begun
            const u = sx(Math.min(x, end)), v = sy(median(ys)); begun ? c.lineTo(u, v) : c.moveTo(u, v); begun = true;
          }
          c.stroke();
          continue;
        }
        const m = new Map();
        for (const p of Q) if (p.g === g) {
          const k = nx <= 60 ? xNum(p) : bin(xNum(p));
          if (!m.has(k)) m.set(k, { xs: [], ys: [] });
          m.get(k).xs.push(xNum(p)); m.get(k).ys.push(tv(p.y, X.logy));
        }
        const keys = [...m.keys()].sort((a, b) => a - b);
        c.strokeStyle = P.find((p) => p.g === g).col; c.beginPath();
        keys.forEach((k, j) => { const b = m.get(k), u = sx(median(b.xs)), v = sy(median(b.ys)); j ? c.lineTo(u, v) : c.moveTo(u, v); });
        c.stroke();
      }
    }
    c.restore();
  }

  /* ------------------------------------------------------------ zoom: draw a rectangle; double click = everything again */
  const zoomKey = (pn) => [pn.xk, pn.yk, X.logx, X.logy].join("|");
  function redraw(pn) {
    drawPanel(pn, X.panels.length === 1);
    pn.canvas.parentElement.querySelector(".x-unzoom").classList.toggle("hidden", !X.zoom[zoomKey(pn)]);
  }
  function startZoom(ev) {
    const cv = ev.target, pn = X.panels[+cv.dataset.n], w = pn?.view;
    if (!w || ev.button) return;
    ev.preventDefault();
    const r = cv.getBoundingClientRect(), clamp = (v, a, b) => Math.max(a, Math.min(b, v));
    const at = (e) => [clamp(e.clientX - r.left, w.L, w.W - w.R), clamp(e.clientY - r.top, w.T, w.H - w.B)];
    const a = at(ev), band = document.createElement("div");
    band.className = "x-band"; cv.parentElement.appendChild(band);
    let b = a;
    const wide = () => !w.cat && Math.abs(b[0] - a[0]) > 8, high = () => Math.abs(b[1] - a[1]) > 8;
    const move = (e) => {
      b = at(e); $("#x-tip").classList.add("hidden");
      const x = wide() ? [a[0], b[0]] : [w.L, w.W - w.R], y = high() ? [a[1], b[1]] : [w.T, w.H - w.B];  // a flat rectangle zooms one axis only
      Object.assign(band.style, { left: cv.offsetLeft + Math.min(...x) + "px", top: cv.offsetTop + Math.min(...y) + "px", width: Math.abs(x[1] - x[0]) + "px", height: Math.abs(y[1] - y[0]) + "px", display: wide() || high() ? "block" : "none" });
    };
    const up = () => {
      window.removeEventListener("mousemove", move); window.removeEventListener("mouseup", up); band.remove();
      if (!wide() && !high()) return;
      const vx = (u) => w.x0 + ((u - w.L) / (w.W - w.L - w.R)) * (w.x1 - w.x0), vy = (v) => w.y0 + ((w.H - w.B - v) / (w.H - w.T - w.B)) * (w.y1 - w.y0);
      X.zoom[zoomKey(pn)] = {
        x: wide() ? [vx(Math.min(a[0], b[0])), vx(Math.max(a[0], b[0]))] : [w.x0, w.x1],
        y: high() ? [vy(Math.max(a[1], b[1])), vy(Math.min(a[1], b[1]))] : [w.y0, w.y1],
      };
      redraw(pn);
    };
    window.addEventListener("mousemove", move); window.addEventListener("mouseup", up);
  }
  function unzoom(pn) { delete X.zoom[zoomKey(pn)]; redraw(pn); }

  /* ------------------------------------------------------------ render */
  function render() {
    if (!$("#view-explore").classList.contains("active")) return;
    syncControls();
    $(".x-controls").classList.toggle("hidden", !table());  // nothing to choose before an experiment is ticked
    const box = $("#x-panels");
    if (!table()) { box.innerHTML = `<div class="x-plot"><div class="x-empty">${$("#x-count").textContent === "loading…" ? "reading the runs… (a large experiment the first time takes a few seconds)" : "Tick one or more experiments on the left. Then choose what goes on the x and y axes; hover a point to see its run."}</div></div>`; $("#x-legend").innerHTML = ""; $("#x-count").textContent = ""; X.panels = []; return; }
    const cm = colourMap(), pairs = [];
    for (const yk of X.ys) for (const xk of X.xs) pairs.push([xk, yk]);
    const big = pairs.length === 1, cols = big ? 1 : box.clientWidth > 1250 ? 3 : 2;
    box.style.gridTemplateColumns = `repeat(${cols}, minmax(0, 1fr))`;
    box.innerHTML = pairs.map(([xk, yk], n) => `<div class="x-plot">${big ? "" : `<h4>${esc(label(yk))}${X.logy ? " (log)" : ""} <span class="faint">vs ${esc(label(xk))}${X.logx && !isCat(xk) ? " (log)" : ""}</span></h4>`}<canvas data-n="${n}" title=""></canvas><button class="btn sm x-unzoom hidden">zoom out</button></div>`).join("");
    X.panels = pairs.map(([xk, yk], n) => ({ xk, yk, canvas: $$("#x-panels canvas")[n], pts: points(xk, yk, cm), proj: [] }));
    X.panels.forEach((pn) => { redraw(pn); pn.canvas.onmousedown = startZoom; pn.canvas.ondblclick = () => unzoom(pn); pn.canvas.parentElement.querySelector(".x-unzoom").onclick = () => unzoom(pn); });
    $$("#x-panels canvas").forEach((cv) => { cv.onmousemove = hover; cv.onmouseleave = () => $("#x-tip").classList.add("hidden"); });
    renderLegend(cm);
    const runs = new Set(); X.panels.forEach((pn) => pn.pts.forEach((p) => runs.add(p.run)));
    $("#x-count").textContent = `${runs.size} run${runs.size === 1 ? "" : "s"}${X.method ? " of " + X.method : ""} · ${pairs.length} chart${pairs.length === 1 ? "" : "s"}`;
    save();
  }
  window.renderExplore = render;

  function renderLegend(cm) {
    const el = $("#x-legend");
    if (!cm) { el.innerHTML = ""; return; }
    if (cm.keys.length > 40) {
      el.innerHTML = `<span class="faint">${cm.keys.length} colours (${esc(label(X.color))}): too many for a legend; hover a point, or colour by something with fewer values</span>`;
      return;
    }
    el.innerHTML = `<button class="btn sm" data-all="1">show all</button><button class="btn sm" data-all="">hide all</button>`
      + cm.keys.map((g) => `<span class="x-leg ${X.hidden.has(g) ? "off" : ""}" data-g="${esc(g)}"><i style="background:${cm.map[g]}"></i>${esc(g)}</span>`).join("")
      + (cm.overflow ? `<span class="faint"> · more than 32 colours: the rest are grey, narrow with method / filter</span>` : "")
      + `<span class="faint"> · click to hide / show · draw a rectangle in the graph to zoom in, double click to zoom out</span>`;
    $$("[data-all]", el).forEach((b) => b.onclick = () => { X.hidden.clear(); if (!b.dataset.all) cm.keys.forEach((g) => X.hidden.add(g)); render(); });
    $$(".x-leg", el).forEach((s) => s.onclick = () => { const g = s.dataset.g; X.hidden.has(g) ? X.hidden.delete(g) : X.hidden.add(g); render(); });
  }

  function options(cols, sel, short) {
    return cols.map((c) => `<option value="${esc(c.key)}" ${c.key === sel ? "selected" : ""}>${esc(c.label)}${!short && c.label !== c.key ? ` · ${esc(c.key)}` : ""}</option>`).join("");
  }
  function multi(el, keys, cols, withCats) {
    /* one metric: a dropdown to switch it. Several: compact chips (x removes one). Always: an "+ add" dropdown. */
    const cc = withCats ? catCols() : [];
    const opts = (k) => options(cols, k) + (cc.length ? `<optgroup label="categories (side by side)">${options(cc, k, true)}</optgroup>` : "");
    const used = new Set(keys);
    const addOpts = `<option value="">+ add a metric…</option>` + options(cols.filter((c) => !used.has(c.key)), "");
    el.innerHTML = (keys.length === 1
      ? `<div class="row"><select class="input" data-n="0">${opts(keys[0])}</select></div>`
      : `<div class="x-chips">${keys.map((k, n) => `<span data-rm="${n}" data-tip="remove">${esc(label(k))} ×</span>`).join("")}</div>`)
      + `<div class="row"><select class="input add-sel">${addOpts}</select></div>`;
    $$("select[data-n]", el).forEach((s) => s.onchange = () => { keys[+s.dataset.n] = s.value; render(); });
    $$("[data-rm]", el).forEach((b) => b.onclick = () => { keys.splice(+b.dataset.rm, 1); render(); });
    el.querySelector(".add-sel").onchange = (e) => { if (e.target.value) { keys.push(e.target.value); render(); } };
  }

  function syncControls() {
    const ms = X.data ? [...new Set((X.data.steps.data.method || []).filter(Boolean))].sort() : [];
    if (X.method && !ms.includes(X.method)) X.method = "";
    $("#x-method").innerHTML = `<option value="">all methods (compare)</option>` + ms.map((m) => `<option value="${esc(m)}" ${m === X.method ? "selected" : ""}>${esc(m)}</option>`).join("");
    if (!table()) { $("#x-xs").innerHTML = ""; $("#x-ys").innerHTML = ""; $("#x-desc").innerHTML = ""; return; }
    const nc = numCols(), cc = catCols(), ok = (k) => colMeta(k) && (colMeta(k).kind === "num" || cc.some((c) => c.key === k));
    X.xs = X.xs.filter(ok); X.ys = X.ys.filter((k) => colMeta(k)?.kind === "num");
    if (!X.xs.length) X.xs = [X.level === "runs" ? "method" : (nc.find((c) => c.key === "budget") || nc[0] || {}).key].filter(Boolean);
    if (!X.ys.length) X.ys = [(nc.find((c) => c.key === "m_r") || nc.find((c) => c.key === "final_quality") || nc.find((c) => c.key === "m_err") || nc[1] || {}).key].filter(Boolean);
    if (X.color && !cc.some((c) => c.key === X.color)) X.color = "";
    multi($("#x-xs"), X.xs, nc, true); multi($("#x-ys"), X.ys, nc, false);
    $("#x-c").innerHTML = `<option value="">one colour</option>` + options(cc, X.color, true); $("#x-c").value = X.color;
    const d = (k) => { const m = colMeta(k); return m ? `<b>${esc(m.label)}</b>${m.desc ? ": " + esc(m.desc) : ""}` : ""; };
    $("#x-desc").innerHTML = [...new Set([...X.xs, ...X.ys])].filter((k) => colMeta(k)?.desc).map((k) => `<div>${d(k)}</div>`).join("");
  }

  /* default colour for the current purpose: methods when comparing, runs (seeds) when looking at one method */
  function autoColour() {
    if (X.colorTouched || !table()) return;
    const T = table(), ok = rowFilter();
    const n = (k) => (T.data[k] ? new Set(T.data[k].filter((v, i) => ok(i) && v !== "")).size : 0);
    const first = (ks) => ks.find((k) => n(k) >= 2 && n(k) <= 8);
    if (X.method) {  // one method: colour by what varies between its runs, with few enough values to read
      X.color = first(["experiment", "pool", "problem", "method_params", "seed"]) || "";
    } else {  // compare: the finest method label that still has distinct values
      const multiExp = X.sel.size > 1;
      const m = n("method_pool") > n("method") ? "method_pool" : "method";
      X.color = multiExp && n("experiment_method") > n(m) ? "experiment_method" : m;
    }
  }

  /* The server sends columns packed (analysis/explore.py _pack): base64 numbers, or distinct texts plus indices. Each
     column is unpacked the first time something reads it, into a plain array with null for "missing". */
  function bytes(s) { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u.buffer; }
  function column(c) {
    if (Array.isArray(c)) return c;
    if (c.levels) return Array.from(new Uint32Array(bytes(c.ix)), (i) => c.levels[i]);
    if (c.f === 8) return Array.from(new Float64Array(bytes(c.v)), (v) => (v === v ? v : null));
    // float32 → the short decimal it stands for (0.3, not 0.30000001192)
    return Array.from(new Float32Array(bytes(c.v)), (v) => (v !== v ? null : Number.isInteger(v) ? v : +v.toPrecision(7)));
  }
  function unpack(d) {
    if (!d.packed) return d;
    for (const t of [d.steps, d.runs]) {
      const lazy = {};
      for (const [k, c] of Object.entries(t.data)) Object.defineProperty(lazy, k, { enumerable: true, configurable: true, get() { const a = column(c); Object.defineProperty(lazy, k, { value: a, enumerable: true }); return a; } });
      t.data = lazy;
    }
    return d;
  }

  let loadSeq = 0;
  async function load() {
    const known = new Set(X.dirs.map((e) => e.dir));
    const dirs = [...X.sel].filter((d) => !X.dirs.length || known.has(d));
    const seq = ++loadSeq;
    if (!dirs.length) { X.data = null; render(); return; }
    $("#x-count").textContent = "loading…";
    if (!X.data) render();  // nothing drawn yet: say that it is reading
    try {
      const data = unpack(await post("/api/explore", { dirs, where: null, packed: true }));
      if (seq !== loadSeq) return;  // a newer selection is already loading
      X.data = data; X.hidden.clear(); X.zoom = {}; autoColour();
    } catch (e) { if (seq === loadSeq) { X.data = null; window.toast?.("explore: " + e.message, true); } }
    render();
  }

  function hover(ev) {
    const tip = $("#x-tip"), pn = X.panels[+ev.target.dataset.n], r = ev.target.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
    let best = null, bd = 100;
    for (const q of pn?.proj || []) { const d = (q.u - mx) ** 2 + (q.v - my) ** 2; if (d < bd) { bd = d; best = q; } }
    if (!best) { tip.classList.add("hidden"); return; }
    const T = table(), p = best.p, i = p.i;
    const val = (k) => { const v = T.data[k]?.[i]; return typeof v === "number" ? fmt(v) : esc(v ?? ""); };
    const line = (k) => (k && T.data[k] ? `<div><span class="faint">${esc(label(k))}</span> ${val(k)}</div>` : "");
    tip.innerHTML = `<div class="mono" style="font-size:11px">${esc(p.run)}</div>`
      + ["experiment", "method", "problem", "seed", "step", p.xk, p.yk].filter((k, n, a) => k && a.indexOf(k) === n).map(line).join("");
    tip.classList.remove("hidden");
    tip.style.left = Math.min(ev.clientX + 14, window.innerWidth - 300) + "px"; tip.style.top = ev.clientY + 12 + "px";
  }

  function exportCsv() {
    const T = table(); if (!T || !X.panels.length) return;
    const ctx = ["experiment", "method", "pool", "problem", "seed", "step"].filter((k) => T.data[k]);
    const q = (v) => (typeof v === "string" && /[,"]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v ?? "");
    const rows = [["run_id", ...ctx, "x_metric", "x", "y_metric", "y"].join(",")];
    for (const pn of X.panels) for (const p of pn.pts) rows.push([q(p.run), ...ctx.map((k) => q(T.data[k][p.i])), p.xk, q(p.x), p.yk, p.y].join(","));
    const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([rows.join("\n")], { type: "text/csv" }));
    a.download = `explore_${X.method || "all"}_${X.ys.join("+")}_vs_${X.xs.join("+")}.csv`; a.click();
  }
  function exportPng() {  // all charts stacked into one image
    const cvs = $$("#x-panels canvas"); if (!cvs.length) return;
    const cols = X.panels.length === 1 ? 1 : Math.round($("#x-panels").clientWidth / cvs[0].clientWidth);
    const w = cvs[0].width, h = Math.max(...cvs.map((c) => c.height)), rows = Math.ceil(cvs.length / cols);
    const out = document.createElement("canvas"); out.width = w * cols; out.height = h * rows;
    const c = out.getContext("2d"); c.fillStyle = css("--surface"); c.fillRect(0, 0, out.width, out.height);
    cvs.forEach((cv, k) => c.drawImage(cv, (k % cols) * w, Math.floor(k / cols) * h));
    const a = document.createElement("a"); a.href = out.toDataURL("image/png"); a.download = `explore_${X.method || "all"}_${X.ys.join("+")}.png`; a.click();
  }

  /* ------------------------------------------------------------ experiment tree */
  function ago(t) {
    const s = Date.now() / 1000 - t;
    if (s < 3600) return Math.max(1, Math.round(s / 60)) + " min";
    if (s < 86400) return Math.round(s / 3600) + " h";
    if (s < 86400 * 60) return Math.round(s / 86400) + " d";
    return new Date(t * 1000).toISOString().slice(0, 10);
  }
  function item(d, name) {
    const n = Math.max(d.runs, d.live);
    return `<label class="x-item ${d.running ? "run" : ""}" title="${esc(d.dir)}"><input type="checkbox" data-d="${esc(d.dir)}" ${X.sel.has(d.dir) ? "checked" : ""}>`
      + `<span class="p">${esc(name)}</span><span class="m">${n} run${n === 1 ? "" : "s"} · ${ago(d.mtime)}</span>`
      + `</label>`;
  }
  function renderDirs() {
    const q = ($("#x-search").value || "").toLowerCase();
    const ds = X.dirs.filter((d) => !q || d.dir.toLowerCase().includes(q));
    const top = [], groups = new Map();
    for (const d of ds) {
      const parts = expName(d.dir).split("/");
      if (parts.length === 1) top.push([d, parts[0]]);
      else { const g = parts[0]; if (!groups.has(g)) groups.set(g, []); groups.get(g).push([d, parts.slice(1).join("/")]); }
    }
    const blocks = [...groups.entries()].map(([g, a]) => ({ t: Math.max(...a.map(([d]) => d.mtime)), html: () => {
      const open = q || X.open.has(g) || a.some(([d]) => X.sel.has(d.dir));
      const runs = a.reduce((s, [d]) => s + Math.max(d.runs, d.live), 0);
      return `<details data-g="${esc(g)}" ${open ? "open" : ""}><summary>${esc(g)}/<span class="n faint">${a.length} experiment${a.length === 1 ? "" : "s"} · ${runs} runs</span></summary>`
        + a.sort((u, v) => v[0].mtime - u[0].mtime).map(([d, n]) => item(d, n)).join("") + `</details>`;
    } })).concat(top.map(([d, n]) => ({ t: d.mtime, html: () => item(d, n) })));
    blocks.sort((a, b) => b.t - a.t);
    $("#x-dirs").innerHTML = blocks.map((b) => b.html()).join("") || `<div class="empty">no experiments${q ? " match" : " yet"}</div>`;
    $$("#x-dirs details").forEach((el) => el.ontoggle = () => { el.open ? X.open.add(el.dataset.g) : X.open.delete(el.dataset.g); save(); });
    $$("#x-dirs input").forEach((i) => i.onchange = () => { i.checked ? X.sel.add(i.dataset.d) : X.sel.delete(i.dataset.d); renderChosen(); load(); });
    $$("#x-dirs .x-item").forEach((el) => el.oncontextmenu = (e) => { e.stopPropagation(); folderMenu(e, $("input", el).dataset.d); });
    renderChosen();
  }
  function renderChosen() {
    $("#x-sel").textContent = X.sel.size ? `${X.sel.size} selected` : "";
    $("#x-chosen").innerHTML = [...X.sel].map((d) => `<span data-d="${esc(d)}" data-tip="remove from the plot">${esc(expName(d))} ×</span>`).join("");
    $$("#x-chosen span").forEach((s) => s.onclick = () => { X.sel.delete(s.dataset.d); renderDirs(); load(); });
  }
  let first = true;
  async function refresh(fresh) {
    let dirs;
    try { const r = await fetch("/api/experiments" + (fresh === true ? "" : "?cached=1")); dirs = await r.json(); } catch (e) { return; }
    const key = JSON.stringify(dirs);
    if (key === X.dirsKey && !first) return;  // unchanged: keep the tree as it is (open groups, scroll)
    X.dirsKey = key; X.dirs = dirs;
    renderDirs();
    if (first) { first = false; if (X.sel.size) load(); }  // preload the experiments chosen last time
  }
  window.refreshExploreDirs = refresh;
  window.forgetExploreDir = (dir) => { if (X.sel.delete(dir)) { renderChosen(); load(); } };

  function init() {
    if (!$("#view-explore")) return;
    restore();
    $("#x-search").oninput = renderDirs;
    $("#x-reload").onclick = () => refresh(true).then(load);
    $("#x-clear").onclick = () => { X.sel.clear(); renderDirs(); load(); };
    const bind = (id, key, ev = "change", f = (e) => e.target.value) => { $(id).addEventListener(ev, (e) => { X[key] = f(e); render(); }); };
    bind("#x-filter", "filter", "input");
    $("#x-level").addEventListener("change", (e) => { X.level = e.target.value; X.xs = []; X.ys = []; render(); });
    $("#x-method").addEventListener("change", (e) => { X.method = e.target.value; X.hidden.clear(); autoColour(); render(); });
    $("#x-c").addEventListener("change", (e) => { X.color = e.target.value; X.colorTouched = true; X.hidden.clear(); render(); });
    $("#x-all").onclick = () => {
      const nc = new Set(numCols().map((c) => c.key));
      X.ys = ALL_METRICS.filter((k) => nc.has(k) && !X.xs.includes(k));
      if (X.level === "steps" && !X.method) toast("tip: pick one method above to see its metrics run by run");
      render();
    };
    for (const k of ["logx", "logy", "lines", "median"]) bind("#x-" + k, k, "change", (e) => e.target.checked);
    bind("#x-size", "size", "input", (e) => +e.target.value);
    $("#x-swap").onclick = () => {
      const xs = X.xs.filter((k) => colMeta(k)?.kind === "num");
      if (!xs.length) return;
      [X.xs, X.ys] = [X.ys, xs]; [X.logx, X.logy] = [X.logy, X.logx]; $("#x-logx").checked = X.logx; $("#x-logy").checked = X.logy; render();
    };
    $("#x-png").onclick = exportPng;
    $("#x-csv").onclick = exportCsv;
    window.addEventListener("resize", () => render());
    $("#theme")?.addEventListener("click", () => setTimeout(render, 0));
    if ($("#view-explore").classList.contains("active")) { refresh().then(() => refresh(true)); render(); }  // opened on #explore: app.js switched before this script was there
  }
  function toast(m) { window.toast?.(m); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
