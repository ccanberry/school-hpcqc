/* hpcqc gui — pictures of the problem and of what the current state says about its solution.
   drawProblem(view0, sv, opts) -> HTML.  view0: the run's problem view (start event), sv: the state view of the
   selected step (step event), both built in src/hpcqc/experiments/views.py. Every mark carries a data-tip. */
"use strict";
(function () {
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const f = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v)) ? "–" : (+v).toFixed(d).replace(/\.?0+$/, (m) => (m.startsWith(".") ? "" : m)) || "0";
  // small probabilities keep two significant digits (a uniform 16-qubit state: 0.0015 %, not "0.0 %")
  const pct = (v) => (v === null || v === undefined) ? "–" : v > 0 && v < 0.001 ? `${(100 * v).toPrecision(2)}%` : `${(100 * v).toFixed(v >= 0.995 || v < 0.01 ? 1 : 0)}%`;
  const dark = () => document.documentElement.dataset.theme === "dark";
  const C = () => dark()
    ? { a: [91, 155, 255], b: [240, 136, 62], ink: "#e6edf3", ink3: "#6b7580", line: "#3a4450", good: "#3fb950", acc: "#5b9bff", surf: "#151b23" }
    : { a: [42, 111, 219], b: [217, 115, 13], ink: "#1f2328", ink3: "#8c959f", line: "#c9d0d7", good: "#1a7f37", acc: "#2a6fdb", surf: "#ffffff" };
  const mix = (p) => { const c = C(); const m = c.a.map((x, i) => Math.round(x + (c.b[i] - x) * Math.max(0, Math.min(1, p)))); return `rgb(${m.join(",")})`; };
  const tip = (t) => `data-tip="${esc(t)}"`;

  function box(pts, W, H, pad) {
    const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const s = Math.min((W - 2 * pad) / Math.max(x1 - x0, 1e-9), (H - 2 * pad) / Math.max(y1 - y0, 1e-9));
    const ox = (W - s * (x1 - x0)) / 2, oy = (H - s * (y1 - y0)) / 2;
    return (p) => [ox + s * (p[0] - x0), oy + s * (y1 - p[1])];
  }
  const bitsHTML = (bits, colorOf) => `<span class="bits">${[...bits].map((b, i) => `<i style="background:${colorOf(b, i)}" ${tip(`qubit ${i} = ${b}`)}></i>`).join("")}</span>`;

  /* ------------------------------------------------------------------ graph: MaxCut, rings, paths */
  function graph(v, sv) {
    const W = 320, H = 220, c = C(), T = box(v.pos, W, H, 26);
    const wmax = Math.max(...v.edges.map((e) => e[2]), 1e-9);
    const p1 = sv && sv.node_p1, ec = sv && sv.edge_cut;
    let svg = `<svg viewBox="0 0 ${W} ${H}" class="pv-svg">`;
    v.edges.forEach((e, k) => {
      const [x1, y1] = T(v.pos[e[0]]), [x2, y2] = T(v.pos[e[1]]);
      const w = 1.2 + 3 * e[2] / wmax, pc = ec ? ec[k] : null;
      const t = `edge ${e[0]}–${e[1]} · weight ${f(e[2])}${pc !== null ? ` · cut with probability ${pct(pc)}` : ""}. A cut edge joins the two sides; MaxCut maximises the total weight of cut edges.`;
      svg += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${c.line}" stroke-width="${w}" stroke-dasharray="${pc !== null && pc < 0.5 ? "4 3" : ""}"/>`;
      if (pc !== null) svg += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${c.good}" stroke-opacity="${pc.toFixed(3)}" stroke-width="${w}"/>`;
      svg += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="transparent" stroke-width="12" ${tip(t)}/>`;
      if (v.weighted) svg += `<text x="${(x1 + x2) / 2}" y="${(y1 + y2) / 2 - 3}" class="pv-w">${f(e[2], 2)}</text>`;
    });
    const best = sv && sv.top && sv.top[0] ? sv.top[0].bits : null;  // colour = side in the most likely cut
    v.pos.forEach((p, i) => {
      const [x, y] = T(p), side = best ? +best[i] : null;
      const t = `node ${i}${best ? ` · side ${side} in the most likely cut (${pct(sv.top[0].p)}). Blue = side 0, orange = side 1. P(side 1) alone is ${pct(p1[i])}: flipping every node gives the same cut, so symmetric states sit at 50 %.` : ""}`;
      svg += `<circle cx="${x}" cy="${y}" r="12" fill="${best ? mix(side) : c.surf}" fill-opacity="${best ? (0.35 + 0.65 * Math.min(1, 2 * sv.top[0].p)).toFixed(2) : 1}" stroke="${c.ink3}" ${tip(t)}/><text x="${x}" y="${y + 4}" class="pv-n">${i}</text>`;
    });
    svg += `</svg>`;
    let txt = "";
    if (sv && sv.top) {
      const best = sv.top[0], cm = sv.C_max ?? v.C_max;
      const col = (b) => mix(b === "1" ? 1 : 0);
      txt += `<div class="pv-h" ${tip("The basis states (bit strings = which side each node is on) with the highest probability in the current state. Sampling the circuit returns these most often.")}>Most likely cuts now</div>`;
      txt += sv.top.slice(0, 4).map((t) => `<div class="pv-row">${bitsHTML(t.bits, col)}<span class="pv-bar"><i style="width:${100 * t.p}%"></i></span><span class="mono">${pct(t.p)}</span><span class="mono" ${tip(`cut value of this bit string; the maximum cut is ${f(cm)}`)}>cut ${f(t.cut)}${cm && Math.abs(t.cut - cm) < 1e-6 ? " ✓" : ""}</span></div>`).join("");
      if (sv.best) txt += `<div class="pv-best" ${tip("The best cut among all states that clearly stood out (probability at least 1 % and twice the uniform value) at any step so far.")}>Best so far: ${bitsHTML(sv.best.bits, col)} cut ${f(sv.best.cut)}${cm ? ` of max ${f(cm)}` : ""}${cm && Math.abs(sv.best.cut - cm) < 1e-6 ? " · optimal ✓" : ""} <span class="faint">(step ${sv.best.step})</span></div>`;
      if (best && best.p < 0.02) txt += `<div class="hint">The state is still spread over many cuts (top probability ${pct(best.p)}).</div>`;
    }
    return svg + txt;
  }

  /* ------------------------------------------------------------------ TSP (feasible subspace or one-hot qubits) */
  function tsp(v, sv) {
    const W = 320, H = 220, c = C();
    if (!v.coords) return `<div class="empty">no city coordinates</div>`;
    const T = box(v.coords, W, H, 22);
    const path = (tour, close = true) => { const p = tour.map((k) => T(v.coords[k])); if (close) p.push(p[0]); return p.map((q) => q.join(",")).join(" "); };
    let svg = `<svg viewBox="0 0 ${W} ${H}" class="pv-svg"><defs><marker id="pv-arr" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="${c.acc}"/></marker></defs>`;
    if (v.opt_tour) svg += `<polyline points="${path(v.opt_tour)}" fill="none" stroke="${c.ink3}" stroke-width="5" stroke-opacity=".25" ${tip(`optimal tour ${v.opt_tour.join("→")}→0, length ${f(v.L_opt)} (grey band)`)}/>`;
    const top = sv && sv.top && sv.top[0];
    if (top) {
      const pts = top.tour.map((k) => T(v.coords[k])); pts.push(pts[0]);
      for (let i = 0; i + 1 < pts.length; i++) {
        const [x1, y1] = pts[i], [x2, y2] = pts[i + 1], mx = x1 + 0.62 * (x2 - x1), my = y1 + 0.62 * (y2 - y1);
        svg += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${c.acc}" stroke-width="2.2" stroke-opacity="${(0.35 + 0.65 * Math.min(1, top.p * 2)).toFixed(2)}"/>`;
        svg += `<line x1="${x1}" y1="${y1}" x2="${mx}" y2="${my}" stroke="transparent" marker-end="url(#pv-arr)"/>`;
      }
      svg += `<polyline points="${path(top.tour)}" fill="none" stroke="transparent" stroke-width="12" ${tip(`most likely tour now: ${top.tour.join("→")}→0, probability ${pct(top.p)}, length ${f(top.L)}${top.opt ? " (optimal)" : ""}`)}/>`;
    }
    v.coords.forEach((p, i) => {
      const [x, y] = T(p);
      svg += i === 0 ? `<rect x="${x - 10}" y="${y - 10}" width="20" height="20" rx="4" fill="${c.surf}" stroke="${c.ink}" ${tip("city 0: the tour starts and ends here (fixed, so every tour is counted once)")}/>` : `<circle cx="${x}" cy="${y}" r="10" fill="${c.surf}" stroke="${c.ink3}" ${tip(`city ${i} at (${f(p[0], 2)}, ${f(p[1], 2)})`)}/>`;
      svg += `<text x="${x}" y="${y + 4}" class="pv-n">${i}</text>`;
    });
    svg += `</svg>`;
    let txt = "";
    if (sv && sv.top) {
      if (v.encoding === "feasible" && v.qubits_hw) txt += `<div class="hint" ${tip("The tour encoding is an exact compression of the circuit: its swap mixers only move amplitude between valid tours, so every other amplitude stays exactly 0 and is not stored.")}>On a quantum computer: <b>${v.qubits_hw} qubits</b> ((n−1)² one-hot + 1 ancilla); simulated exactly with the ${v.F ? Number(v.F).toLocaleString() : ""} tour amplitudes.</div>`;
      if (v.encoding !== "feasible") txt += `<div class="pv-row" ${tip("Probability that a measurement gives a valid tour (every city once, one city per position). The one-hot encoding also contains invalid bit strings; the penalty term pushes probability away from them.")}><span>valid tours</span><span class="pv-bar"><i style="width:${100 * sv.feas}%"></i></span><span class="mono">${pct(sv.feas)}</span></div>`;
      txt += `<div class="pv-h" ${tip("The tours with the highest probability in the current state. A tour and its reverse are the same cycle, so they are merged (probabilities added). For the one-hot encoding these are probabilities of measuring that valid tour.")}>Most likely tours now</div>`;
      txt += sv.top.slice(0, 4).map((t) => `<div class="pv-row"><span class="mono">${t.tour.join("→")}→0</span><span class="pv-bar"><i style="width:${100 * t.p}%"></i></span><span class="mono">${pct(t.p)}</span><span class="mono" ${tip(`tour length; optimal ${f(v.L_opt)}`)}>L ${f(t.L)}${t.opt ? " ✓" : ""}</span></div>`).join("");
      if (sv.best) txt += `<div class="pv-best" ${tip("The shortest tour among all tours that clearly stood out (probability at least 1 % and four times the uniform value) at any step so far.")}>Best so far: <span class="mono">${sv.best.tour.join("→")}→0</span> L ${f(sv.best.L)}${sv.best.opt ? " · optimal ✓" : ` (opt ${f(v.L_opt)})`} <span class="faint">(step ${sv.best.step})</span></div>`;
      const P = sv.pos_prob, m = P.length;
      txt += `<div class="pv-h" ${tip("Row = city, column = position in the tour (after city 0). Cell = probability that the city sits at that position. A solved state has one dark cell per row and column.")}>City × position</div><table class="pv-heat"><tr><th></th>${Array.from({ length: m }, (_, i) => `<th>${i + 1}</th>`).join("")}</tr>` +
        P.map((row, u) => `<tr><th>${u + 1}</th>${row.map((x, i) => `<td style="background:${mix(1)};opacity:${(0.08 + 0.92 * x).toFixed(2)}" ${tip(`city ${u + 1} at position ${i + 1}: ${pct(x)}`)}>${x >= 0.15 ? Math.round(100 * x) : ""}</td>`).join("")}</tr>`).join("") + `</table>`;
      if (sv.top_invalid && sv.top_invalid.length) txt += `<div class="hint">Most likely invalid bit strings: ${sv.top_invalid.slice(0, 2).map((b) => `<span class="mono">${b.bits}</span> (${pct(b.p)})`).join(", ")}</div>`;
    }
    return svg + txt;
  }

  /* ------------------------------------------------------------------ molecules */
  const RAD = { H: 9, He: 9, Li: 15, Be: 14, B: 13, C: 13, N: 12, O: 12, F: 11 };
  function molecule(v, sv) {
    const c = C(), W = 320, H = 70;
    const z = v.coords.map((p) => p[2]), zx = v.coords.map((p) => p[0]);
    const flat = Math.max(...zx) - Math.min(...zx) < 1e-6;
    const pts = v.coords.map((p) => [p[2], flat ? 0 : p[0]]);
    const span = Math.max(...z) - Math.min(...z) || 1, s = (W - 50) / span, x0 = Math.min(...z);
    const P = (p) => [25 + s * (p[0] - x0), H / 2 - s * p[1]];
    const order = pts.map((p, i) => i).sort((a, b) => pts[a][0] - pts[b][0]);
    let svg = `<svg viewBox="0 0 ${W} ${H}" class="pv-svg mol">`;
    for (let k = 0; k + 1 < order.length; k++) {
      const [x1, y1] = P(pts[order[k]]), [x2, y2] = P(pts[order[k + 1]]);
      const d = Math.hypot(pts[order[k]][0] - pts[order[k + 1]][0], pts[order[k]][1] - pts[order[k + 1]][1]);
      svg += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${c.line}" stroke-width="3" ${tip(`${v.atoms[order[k]]}–${v.atoms[order[k + 1]]} distance ${f(d, 2)} Å`)}/><text x="${(x1 + x2) / 2}" y="${y1 - 8}" class="pv-w">${f(d, 2)} Å</text>`;
    }
    v.atoms.forEach((a, i) => {
      const [x, y] = P(pts[i]), r = RAD[a] || 12;
      svg += `<circle cx="${x}" cy="${y}" r="${r}" fill="${a === "H" ? c.surf : mix(0.15)}" stroke="${c.ink3}" ${tip(`${a} atom ${i} at z = ${f(v.coords[i][2], 2)} Å`)}/><text x="${x}" y="${y + 4}" class="pv-n">${a}</text>`;
    });
    svg += `</svg>`;
    let out = svg + `<div class="pv-sub">${esc(v.name)} · ${v.electrons} electrons in ${v.qubits} spin orbitals (qubits) · STO-3G</div>`;
    // orbital occupation: spatial orbital k = wires 2k (alpha), 2k+1 (beta); lowest at the bottom
    const nso = v.qubits / 2, occ = sv && sv.occ, hf = v.hf_occ || [];
    const rows = [];
    for (let k = nso - 1; k >= 0; k--) {
      const a = 2 * k, b = 2 * k + 1, inHF = hf[a] === 1;
      const cell = (q, arrow) => {
        const o = occ ? occ[q] : null;
        return `<span class="orb" ${tip(`spin orbital ${q} (${arrow === "↑" ? "alpha" : "beta"}, qubit ${q}) · start (Hartree–Fock): ${hf[q] ? "occupied" : "empty"}${o !== null ? ` · now occupied with probability ${pct(o)}` : ""}`)}><i style="height:${o === null ? 0 : 100 * o}%"></i><b>${hf[q] ? arrow : ""}</b></span>`;
      };
      rows.push(`<div class="orb-row"><span class="orb-l" ${tip(inHF ? "occupied in the Hartree–Fock start state" : "virtual: empty in the Hartree–Fock start state. Probability here is electron correlation, which HF misses.")}>${k}${inHF ? "" : "*"}</span>${cell(a, "↑")}${cell(b, "↓")}<span class="mono faint">${occ ? f(occ[a] + occ[b], 2) : ""}</span></div>`);
    }
    out += `<div class="pv-h" ${tip("Each row is a spatial orbital (lowest at the bottom) with an alpha (↑) and a beta (↓) spin orbital. Arrows = occupation in the start state (Hartree–Fock). Fill = probability the orbital is occupied in the current state. * marks virtual orbitals. Electrons moving into virtual orbitals is the correlation that lowers the energy below HF.")}>Orbital occupation: start (arrows) vs now (fill)</div><div class="orbs">${rows.join("")}</div>`;
    if (sv && sv.top) {
      out += `<div class="pv-h" ${tip("The Slater determinants (electron configurations) with the largest weight in the current state, relative to Hartree–Fock: single / double = one / two electrons moved into virtual orbitals.")}>Leading configurations now</div>`;
      out += sv.top.slice(0, 5).map((t) => `<div class="pv-row"><span class="mono" ${tip(`bit string over spin orbitals 0..${v.qubits - 1} (1 = occupied)`)}>${t.bits.replace(/(..)/g, "$1 ").trim()}</span><span class="badge">${esc(t.exc || "")}</span><span class="pv-bar"><i style="width:${100 * t.p}%"></i></span><span class="mono">${pct(t.p)}</span></div>`).join("");
      if (sv.hf_weight !== null && sv.hf_weight !== undefined) out += `<div class="hint" ${tip("Weight of the start determinant in the current state. 100 % = still the HF state; strongly correlated molecules (stretched H4/H8) end far below that.")}>HF weight ${pct(sv.hf_weight)}</div>`;
    }
    return out;
  }

  /* ------------------------------------------------------------------ spin chains */
  function spins(v, sv) {
    const c = C(), n = v.n, W = 320, H = 70, dx = (W - 30) / Math.max(n - 1, 1);
    let svg = `<svg viewBox="0 0 ${W} ${H}" class="pv-svg mol">`;
    for (let i = 0; i < n; i++) {
      const x = 15 + i * dx, z = sv && sv.z ? sv.z[i] : 0;
      svg += `<circle cx="${x}" cy="${H / 2}" r="9" fill="${mix((1 - z) / 2)}" stroke="${c.ink3}" ${tip(`site ${i} · ⟨Z⟩ = ${f(z)} (blue = up, orange = down)`)}/>`;
      if (Math.abs(z) > 0.05) svg += `<line x1="${x}" y1="${H / 2}" x2="${x}" y2="${H / 2 - 24 * z}" stroke="${c.ink}" stroke-width="2"/>`;
    }
    svg += `</svg>`;
    const col = (b) => mix(b === "1" ? 1 : 0);
    return svg + (sv && sv.top ? `<div class="pv-h">Most likely bit strings now</div>` + sv.top.slice(0, 4).map((t) => `<div class="pv-row">${bitsHTML(t.bits, col)}<span class="pv-bar"><i style="width:${100 * t.p}%"></i></span><span class="mono">${pct(t.p)}</span></div>`).join("") : "");
  }

  window.drawProblem = function (v, sv) {
    if (!v) return `<div class="empty">No problem picture for this run: runs started before this feature (or replayed from a JSON without a live file) have none.</div>`;
    if (sv && sv.error) return `<div class="alert bad">picture failed: ${esc(sv.error)}</div>`;
    if (v.kind === "graph") return graph(v, sv);
    if (v.kind === "tsp") return tsp(v, sv);
    if (v.kind === "molecule") return molecule(v, sv);
    if (v.kind === "spins") return spins(v, sv);
    return `<div class="empty">No picture for this problem type.</div>`;
  };
})();
