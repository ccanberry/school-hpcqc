/* Minimal SVG line charts for the hpcqc gui (no dependencies).
 * new LineChart(el, {xLabel, yLabel, logX, logY, xInt, onClick, yFmt})
 * chart.update(series, {refs, logY, logX})
 *   series: [{id, name, color, pts: [[x, y, meta?], ...], width, opacity, dash, lower: Set(indices drawn as ▲)}]
 *   refs:   [{y, label}] horizontal reference lines
 */
(function () {
  const NS = "http://www.w3.org/2000/svg";

  function fmt(v) {
    if (v === null || v === undefined || !isFinite(v)) return "–";
    const a = Math.abs(v);
    if (a < 1e-12) return "0";  // floating-point noise (e.g. the energy of the start state), not a value
    if (a !== 0 && (a >= 1e5 || a < 1e-3)) return v.toExponential(2).replace("e+", "e").replace(/\.?0+e/, "e");
    if (a >= 1000) return Math.round(v).toLocaleString("en-US");
    return (+v.toPrecision(4)).toString();
  }

  function niceStep(span, n) {
    const raw = span / Math.max(n, 1);
    const p = Math.pow(10, Math.floor(Math.log10(raw)));
    const f = raw / p;
    return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p;
  }

  function linTicks(lo, hi, n, int) {
    if (hi === lo) { hi = lo + 1; lo = lo - (int ? 0 : 1); }
    let step = niceStep(hi - lo, n);
    if (int) step = Math.max(1, Math.round(step));
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toPrecision(12));
    return out;
  }

  function logTicks(lo, hi) {
    const a = Math.floor(Math.log10(lo)), b = Math.ceil(Math.log10(hi));
    const out = [];
    const mult = b - a <= 1 ? [1, 2, 5] : b - a <= 3 ? [1, 3] : [1];
    const every = Math.max(1, Math.ceil((b - a) / 6));
    for (let e = a; e <= b; e += every) for (const m of mult) {
      const v = m * Math.pow(10, e);
      if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v);
    }
    return out;
  }

  function el(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }

  class LineChart {
    constructor(host, opts = {}) {
      this.host = host;
      this.o = Object.assign({ xLabel: "", yLabel: "", logX: false, logY: false, xInt: false, yFmt: fmt, xFmt: fmt }, opts);
      this.series = [];
      this.refs = [];
      this.svg = el("svg", {}, host);
      this.tip = document.createElement("div");
      this.tip.className = "tip hidden";
      host.appendChild(this.tip);
      this.empty = document.createElement("div");
      this.empty.className = "chart-empty";
      host.appendChild(this.empty);
      this.svg.addEventListener("mousemove", (e) => this._hover(e));
      this.svg.addEventListener("mouseleave", () => { this.tip.classList.add("hidden"); if (this.cross) this.cross.setAttribute("opacity", 0); });
      this.svg.addEventListener("click", (e) => { if (this.o.onClick && this._hx !== undefined) this.o.onClick(this._hx, this._hs); });
      new ResizeObserver(() => this.render()).observe(host);
    }

    update(series, opts = {}) {
      this.series = series;
      this.refs = opts.refs || [];
      if (opts.logY !== undefined) this.o.logY = opts.logY;
      if (opts.logX !== undefined) this.o.logX = opts.logX;
      if (opts.yLabel !== undefined) this.o.yLabel = opts.yLabel;
      if (opts.empty !== undefined) this.o.emptyText = opts.empty;
      this.render();
    }

    _ok(x, y) {
      return isFinite(x) && isFinite(y) && x !== null && y !== null && (!this.o.logX || x > 0) && (!this.o.logY || y > 0);
    }

    render() {
      const W = this.host.clientWidth, H = this.host.clientHeight;
      if (!W || !H) return;
      const svg = this.svg;
      while (svg.firstChild) svg.removeChild(svg.firstChild);
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      for (const s of this.series) for (const p of s.pts) {
        if (!this._ok(p[0], p[1])) continue;
        if (p[0] < x0) x0 = p[0]; if (p[0] > x1) x1 = p[0];
        if (p[1] < y0) y0 = p[1]; if (p[1] > y1) y1 = p[1];
      }
      const any = x1 >= x0;
      for (const r of this.refs) if (r.y !== null && isFinite(r.y) && (!this.o.logY || r.y > 0)) { y0 = Math.min(y0, r.y); y1 = Math.max(y1, r.y); }
      if (!any) {
        this.empty.textContent = this.o.emptyText || "no data yet";
        this.empty.classList.remove("hidden");
        this.scale = null;
        return;
      }
      this.empty.classList.add("hidden");
      const L = this.o.logX, LY = this.o.logY;
      if (x0 === x1) { if (L) { x0 /= 2; x1 *= 2; } else { x1 = x0 + 1; } }
      else if (L) { const f = Math.pow(x1 / x0, 0.04); x0 /= f; x1 *= f; }  // markers at the ends stay whole
      else { const pad = (x1 - x0) * 0.02; x0 -= pad; x1 += pad; }
      if (LY) {
        if (y0 === y1) { y0 /= 3; y1 *= 3; } else { const f = Math.pow(y1 / y0, 0.06); y0 /= f; y1 *= f; }
      } else {
        const pad = (y1 - y0) * 0.07 || Math.abs(y0) * 0.1 || 1;
        y0 -= pad; y1 += pad;
      }
      const xt = L ? logTicks(x0, x1) : linTicks(x0, x1, Math.max(3, Math.floor(W / 80)), this.o.xInt);
      const yt = LY ? logTicks(y0, y1) : linTicks(y0, y1, Math.max(3, Math.floor(H / 45)), false);
      const yl = yt.map(this.o.yFmt);
      const m = { l: Math.max(34, 8 + 6.2 * Math.max(...yl.map((s) => s.length))), r: 12, t: 8, b: this.o.xLabel ? 34 : 22 };
      const fx = (v) => m.l + (L ? (Math.log10(v) - Math.log10(x0)) / (Math.log10(x1) - Math.log10(x0)) : (v - x0) / (x1 - x0)) * (W - m.l - m.r);
      const fy = (v) => H - m.b - (LY ? (Math.log10(v) - Math.log10(y0)) / (Math.log10(y1) - Math.log10(y0)) : (v - y0) / (y1 - y0)) * (H - m.t - m.b);
      this.scale = { fx, fy, m, W, H, x0, x1, L };

      const g = el("g", { class: "grid" }, svg);
      yt.forEach((v, i) => {
        const y = fy(v);
        if (y < m.t - 1 || y > H - m.b + 1) return;
        el("line", { x1: m.l, x2: W - m.r, y1: y, y2: y, "stroke-width": 1 }, g);
        const t = el("text", { x: m.l - 6, y: y + 3.5, "text-anchor": "end" }, svg);
        t.textContent = yl[i];
      });
      const ax = el("g", { class: "axis" }, svg);
      el("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b }, ax);
      xt.forEach((v) => {
        const x = fx(v);
        if (x < m.l - 1 || x > W - m.r + 1) return;
        el("line", { x1: x, x2: x, y1: H - m.b, y2: H - m.b + 4 }, ax);
        const t = el("text", { x, y: H - m.b + 15, "text-anchor": "middle" }, svg);
        t.textContent = this.o.xFmt(v);
      });
      if (this.o.xLabel) {
        const t = el("text", { x: W - m.r, y: H - 3, "text-anchor": "end" }, svg);
        t.textContent = this.o.xLabel;
      }
      for (const r of this.refs) {
        if (!isFinite(r.y) || (LY && r.y <= 0)) continue;
        const y = fy(r.y);
        el("line", { x1: m.l, x2: W - m.r, y1: y, y2: y, stroke: "var(--ink-3)", "stroke-dasharray": "4 4", "stroke-width": 1 }, svg);
        if (r.label) {
          const t = el("text", { x: W - m.r - 2, y: y - 4, "text-anchor": "end" }, svg);
          t.textContent = r.label;
        }
      }
      const clip = "c" + Math.random().toString(36).slice(2);
      const cp = el("clipPath", { id: clip }, svg);
      el("rect", { x: m.l, y: m.t - 4, width: W - m.l - m.r + 6, height: H - m.t - m.b + 8 }, cp);
      const lines = el("g", { "clip-path": `url(#${clip})` }, svg);
      const order = [...this.series].sort((a, b) => (a.width || 2) - (b.width || 2));
      // plateaus: a light band over the steps where the curve is flat (behind the lines)
      for (const s of order) for (const [i0, i1, strong] of s.bands || []) {
        const a = s.pts[i0], b = s.pts[i1];
        if (!a || !b || !this._ok(a[0], a[1]) || !this._ok(b[0], b[1])) continue;
        const half = (i, j) => { const q = s.pts[j]; return q && this._ok(q[0], q[1]) ? (fx(s.pts[i][0]) + fx(q[0])) / 2 : fx(s.pts[i][0]); };
        const X0 = half(i0, i0 - 1), X1 = Math.max(half(i1, i1 + 1), X0 + 3);  // half a step beyond each end: bands touch
        el("rect", { x: X0, y: m.t, width: X1 - X0, height: H - m.t - m.b, fill: s.color, opacity: (strong ? 0.16 : 0.08) * (s.opacity ?? 1) }, lines);
      }
      for (const s of order) {
        let d = "", pen = false, last = null;
        s.pts.forEach((p) => {
          if (!this._ok(p[0], p[1])) { pen = false; return; }
          const X = fx(p[0]).toFixed(1), Y = fy(p[1]).toFixed(1);
          d += (pen ? "L" : "M") + X + " " + Y;
          pen = true; last = [X, Y];
        });
        if (!d) continue;
        el("path", {
          d, fill: "none", stroke: s.color, "stroke-width": s.width || 2, "stroke-linejoin": "round", "stroke-linecap": "round",
          opacity: s.opacity === undefined ? 1 : s.opacity, "stroke-dasharray": s.dash || "",
        }, lines);
        if (s.lower) for (const i of s.lower) {
          const p = s.pts[i];
          if (!p || !this._ok(p[0], p[1])) continue;
          const X = fx(p[0]), Y = fy(p[1]);
          el("path", { d: `M${X} ${Y - 5}L${X + 4.5} ${Y + 3}L${X - 4.5} ${Y + 3}Z`, fill: "var(--surface)", stroke: s.color, "stroke-width": 1.5, opacity: s.opacity ?? 1 }, lines);
        }
        for (const mk of s.marks || []) {  // ◆ stuck, ■ flat from the start
          const p = s.pts[mk.i];
          if (!p || !this._ok(p[0], p[1])) continue;
          const X = fx(p[0]), Y = fy(p[1]), r = 5.5;
          if (mk.kind === "x") {  // ✕ optimizer did not end cleanly
            el("path", { d: `M${X - 4.5} ${Y - 4.5}L${X + 4.5} ${Y + 4.5}M${X + 4.5} ${Y - 4.5}L${X - 4.5} ${Y + 4.5}`, stroke: s.color, "stroke-width": 2.2, "stroke-linecap": "round", opacity: s.opacity ?? 1 }, lines);
            continue;
          }
          const d = mk.kind === "start" ? `M${X - r + 1} ${Y - r + 1}h${2 * r - 2}v${2 * r - 2}h${2 - 2 * r}Z` : `M${X} ${Y - r - 1}L${X + r} ${Y}L${X} ${Y + r + 1}L${X - r} ${Y}Z`;
          el("path", { d, fill: "var(--surface)", stroke: s.color, "stroke-width": 2, opacity: s.opacity ?? 1 }, lines);
        }
        if (last && s.markLast !== false && !s.dash) {
          el("circle", { cx: last[0], cy: last[1], r: 4, fill: s.color, stroke: "var(--surface)", "stroke-width": 2, opacity: s.opacity ?? 1 }, lines);
        }
      }
      this.cross = el("line", { y1: m.t, y2: H - m.b, stroke: "var(--ink-3)", "stroke-width": 1, opacity: 0 }, svg);
      this.dots = el("g", {}, svg);
      el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent", style: this.o.onClick ? "cursor:pointer" : "" }, svg);
    }

    _hover(e) {
      const sc = this.scale;
      if (!sc) return;
      const r = this.svg.getBoundingClientRect();
      const mx = (e.clientX - r.left) * (sc.W / r.width);
      let best = null;
      for (const s of this.series) {
        if (s.noHover) continue;
        for (const p of s.pts) {
          if (!this._ok(p[0], p[1])) continue;
          const d = Math.abs(sc.fx(p[0]) - mx);
          if (!best || d < best.d) best = { d, x: p[0], s };
        }
      }
      if (!best) return;
      this._hx = best.x; this._hs = best.s;
      const X = sc.fx(best.x);
      this.cross.setAttribute("x1", X); this.cross.setAttribute("x2", X); this.cross.setAttribute("opacity", 0.6);
      while (this.dots.firstChild) this.dots.removeChild(this.dots.firstChild);
      const rows = [];
      for (const s of this.series) {
        if (s.noHover) continue;
        let q = null;
        for (const p of s.pts) if (this._ok(p[0], p[1]) && (!q || Math.abs(sc.fx(p[0]) - X) < Math.abs(sc.fx(q[0]) - X))) q = p;
        if (!q || Math.abs(sc.fx(q[0]) - X) > 14) continue;
        el("circle", { cx: sc.fx(q[0]), cy: sc.fy(q[1]), r: 3.5, fill: s.color, stroke: "var(--surface)", "stroke-width": 1.5 }, this.dots);
        rows.push({ s, y: q[1], meta: q[2] });
      }
      rows.sort((a, b) => b.y - a.y);
      const shown = rows.slice(0, 10);
      this.tip.innerHTML = `<div class="x">${this.o.xLabel || "x"} ${this.o.xFmt(best.x)}</div>` +
        shown.map((r) => `<div class="r"><i style="background:${r.s.color}"></i><span>${esc(r.s.name)}</span><b>${r.meta && r.meta.prefix ? r.meta.prefix : ""}${this.o.yFmt(r.y)}</b></div>${r.meta && r.meta.note ? `<div class="note">${esc(r.meta.note)}</div>` : ""}`).join("") +
        (rows.length > shown.length ? `<div class="faint">+${rows.length - shown.length} more</div>` : "");
      this.tip.classList.remove("hidden");
      const tw = this.tip.offsetWidth, th = this.tip.offsetHeight;
      let left = (X / sc.W) * r.width + 14, top = e.clientY - r.top - th / 2;
      if (left + tw > r.width) left = (X / sc.W) * r.width - tw - 14;
      top = Math.max(-10, Math.min(top, r.height - th + 10));
      this.tip.style.left = left + "px"; this.tip.style.top = top + "px";
    }
  }

  function esc(s) {
    return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  }

  window.LineChart = LineChart;
  window.fmtNum = fmt;
  window.esc = esc;
})();
