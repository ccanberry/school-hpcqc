/* hpcqc gui — the problem builder. QAOA: set a few parameters, press Create: the server builds the exact
   instance the harness will run (same generator, same seed) and returns it with its classical optimum, drawn in
   red (the maximum cut / the shortest tour, found by enumeration). "Add to problems" adds that instance.
   MaxCut: {type: maxcut, n, graph: connected (connectivity p, 1 = complete) | 3regular, p, weighted, seed}.
   TSP: {type: tsp, cities, seed, encoding}: n cities uniform in the unit square, every pair connected, cost = the
   straight-line distance (the standard random Euclidean TSP; seed 9100/9101/9102 with 4/5/6 cities = the presets
   tsp4f/tsp5f/tsp6f). VQE: molecules and spin chains. */
"use strict";
(function () {
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const W = 440, H = 300, PAD = 22;
  const B = { family: null, mode: "maxcut",
    mc: { n: 8, graph: "connected", p: 0.5, weighted: true, seed: 9000 },
    tsp: { n: 5, seed: 9100, enc: "feasible" },
    inst: { maxcut: null, tsp: null }, busy: false, err: null,
    vqeKind: "molecule", mol: null, bond: null, mols: null, spin: "tfim", spinN: 6, h: 0.5, delta: 1.5 };
  let addFn = null;
  const r2 = (v) => Math.round(v * 100) / 100;
  const toast = (m, bad) => window.toast && window.toast(m, bad);

  function specOf() {
    if (B.mode === "tsp") return { type: "tsp", cities: B.tsp.n, seed: B.tsp.seed, encoding: B.tsp.enc };
    const m = B.mc, s = { type: "maxcut", n: m.n, graph: m.graph, weighted: m.weighted, seed: m.seed };
    if (m.graph === "connected") s.p = m.p;
    return s;
  }
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  function create() {
    const spec = specOf(), mode = B.mode;
    B.busy = true; B.err = null; render();
    return fetch("/api/instance", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ problem: spec }) })
      .then((r) => r.json())
      .then((j) => { if (j.error) throw new Error(j.error); B.inst[mode] = { ...j, spec }; })
      .catch((e) => { B.err = String(e.message || e).replace(/^\w+Error: /, ""); })
      .finally(() => { B.busy = false; render(); });
  }

  /* ---------------- drawing */
  function fit(P) {  // points -> pixel boxes, keeping the aspect ratio
    const xs = P.map((p) => p[0]), ys = P.map((p) => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const s = Math.min((W - 2 * PAD) / Math.max(x1 - x0, 1e-9), (H - 2 * PAD) / Math.max(y1 - y0, 1e-9));
    const ox = (W - s * (x1 - x0)) / 2, oy = (H - s * (y1 - y0)) / 2;
    return P.map((p) => [ox + s * (p[0] - x0), H - oy - s * (p[1] - y0)]);
  }
  function drawMaxcut(I) {
    const v = I.view, P = fit(v.pos), cut = new Set(I.cut), wmax = Math.max(...v.edges.map((e) => e[2]));
    let g = "";
    v.edges.forEach(([a, b, w], k) => {
      const c = cut.has(k), sw = v.weighted ? 1 + 3 * w / wmax : 2;
      g += `<line x1="${P[a][0]}" y1="${P[a][1]}" x2="${P[b][0]}" y2="${P[b][1]}" class="b-edge ${c ? "opt" : ""}" style="stroke-width:${sw.toFixed(2)}" data-tip="edge ${a}–${b}, weight ${r2(w)}${c ? " — cut by the maximum cut" : ""}"/>`;
    });
    P.forEach(([x, y], i) => { g += `<circle cx="${x}" cy="${y}" r="11" class="b-pt s${I.side[i]}" data-tip="node ${i}: side ${I.side[i] ? "B" : "A"} of the maximum cut"/><text x="${x}" y="${y + 4}" class="b-lbl">${i}</text>`; });
    return g;
  }
  function drawTsp(I) {
    const v = I.view, P = fit(v.coords), n = P.length, E = (a, b) => Math.hypot(v.coords[a][0] - v.coords[b][0], v.coords[a][1] - v.coords[b][1]);
    let dmax = 0; for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) dmax = Math.max(dmax, E(a, b));
    const D = (a, b) => E(a, b) / dmax;  // the harness's costs: distance / the largest distance
    let g = "";
    for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) g += `<line x1="${P[a][0]}" y1="${P[a][1]}" x2="${P[b][0]}" y2="${P[b][1]}" class="b-road" data-tip="${a}–${b}: cost ${r2(D(a, b))} (straight-line distance, the longest connection = 1)"/>`;
    const t = v.opt_tour || [];
    if (t.length) g += `<polygon points="${t.map((k) => P[k].join(",")).join(" ")}" class="b-tour opt" data-tip="the shortest tour ${t.join("→")}→0, length ${r2(I.L_opt)}"/>`;
    P.forEach(([x, y], i) => {
      g += i === 0 ? `<rect x="${x - 10}" y="${y - 10}" width="20" height="20" rx="4" class="b-pt" data-tip="city 0: the start (fixed)"/>` : `<circle cx="${x}" cy="${y}" r="10" class="b-pt" data-tip="city ${i}"/>`;
      g += `<text x="${x}" y="${y + 4}" class="b-lbl">${i}</text>`;
    });
    return g;
  }
  function summary(I) {
    if (I.kind === "tsp") return `<b>${esc(I.name)}</b> · ${I.qubits} qubits · shortest tour <b>${r2(I.L_opt)}</b> <span class="faint">(red)</span>`;
    return `<b>${esc(I.name)}</b> · ${I.qubits} qubits · ${I.view.edges.length} edges · maximum cut <b>${r2(I.C_max)}</b> <span class="faint">(red edges)</span>`;
  }
  const SUB = (n) => String(n).replace(/\d/g, (d) => "₀₁₂₃₄₅₆₇₈₉"[d]);
  const formula = (atoms) => { const c = {}; atoms.forEach((a) => (c[a] = (c[a] || 0) + 1)); return Object.entries(c).map(([a, k]) => a + (k > 1 ? SUB(k) : "")).join(""); };
  const devBadge = (q, d) => {
    const amps = q !== null ? `${q} qubits = 2^${q} amplitudes` : `${Number(d).toLocaleString()} tour amplitudes`;
    return (q !== null ? q >= 15 : d >= 32768)
      ? `<span class="badge acc" data-tip="${amps}: from 2^15 = 32 768 amplitudes the GPU is faster than the CPU (measured on this laptop: 2–20× for qubit problems; 1.7× for 9 cities, 2.2× for 10 cities in the tour encoding)">GPU recommended</span>`
      : `<span class="badge" data-tip="${amps}: below 2^15 = 32 768 amplitudes the CPU is faster (GPU kernel-launch overhead)">CPU recommended</span>`;
  };
  let allowed = null;  // the kinds the selected methods are made for (null = both)
  window.builderTasks = function (fams) {
    const a = fams && fams.length ? fams.slice().sort() : null;
    if (same(a, allowed)) return;
    allowed = a;
    if (allowed && B.family && !allowed.includes(B.family)) B.family = null;
    if (allowed && allowed.length === 1 && !B.family) B.family = allowed[0];
    render();
  };
  function famBar() {
    const card = (v, t, d) => `<button class="tile b-fam ${B.family === v ? "sel" : ""}" data-fam="${v}"><span class="tt"><span class="nm sans">${t}</span><span class="tick">✓</span></span><span class="ds">${d}</span></button>`;
    const show = (v) => !allowed || allowed.includes(v);
    return `<div class="b-fams">${!show("vqe") ? "" : card("vqe", "VQE — ground-state energy", "molecules (H₂ … H₈, LiH, BeH₂) and spin chains (TFIM, Heisenberg). Pick one; qubits follow from it.")}${!show("qaoa") ? "" : card("qaoa", "QAOA — combinatorial", "MaxCut graphs and travelling-salesman tours. Set the size, press Create; the classical optimum is drawn in red.")}</div>`;
  }
  function render() {
    const host = document.getElementById("b-body"); if (!host) return;
    if (!B.family) { host.innerHTML = famBar(); wireFam(); return; }
    if (B.family === "vqe") { renderVqe(host); return; }
    const isT = B.mode === "tsp", I = B.inst[B.mode], stale = I && !same(I.spec, specOf());
    const ctl = isT
      ? `<label class="lbl-sm">cities</label><input class="input sm" id="b-n" type="number" min="3" max="${B.tsp.enc === "feasible" ? 10 : 6}" value="${B.tsp.n}" style="width:60px">
         <label class="lbl-sm">encoding</label><select class="input sm" id="b-enc" data-tip="feasible tours: constraint-preserving swap mixers, (n−1)² + 1 qubits, simulated exactly on the valid tours. one-hot + penalty: X mixer, (n−1)² qubits simulated in full (up to 6 cities). one-hot ring-XY: XY mixer, (n−1)² qubits."><option value="feasible">feasible tours</option><option value="onehot_penalty">one-hot + penalty</option><option value="onehot_ring_xy">one-hot ring-XY</option></select>`
      : `<label class="lbl-sm">nodes</label><input class="input sm" id="b-n" type="number" min="2" max="24" value="${B.mc.n}" style="width:60px">
         <select class="input sm" id="b-kind" data-tip="random: connected, a random tree plus every other pair with probability p. 3-regular: every node has 3 neighbours (needs an even number of nodes). spin glass: every pair is connected, with positive and negative weights; the hardest kind."><option value="connected">random</option><option value="3regular">3-regular</option><option value="spin_glass">spin glass</option></select>
         ${B.mc.graph === "connected" ? `<label class="lbl-sm" data-tip="connectivity: the probability that two nodes are connected (beyond a random tree that keeps the graph connected). 0 = a tree, 1 = every node connected to every other.">connectivity p</label><input id="b-p" type="range" min="0" max="1" step="0.05" value="${B.mc.p}" style="width:110px"><b id="b-pv" class="mono">${B.mc.p.toFixed(2)}</b>` : ""}
         <select class="input sm" id="b-wmode" data-tip="weighted: each edge gets a random weight in (0, 1] from the seed. all 1: unweighted MaxCut."><option value="weighted">weighted</option><option value="unit">all weights 1</option></select>`;
    const seed = isT ? B.tsp.seed : B.mc.seed;
    let canvas;
    if (I) canvas = `<svg id="b-svg" viewBox="0 0 ${W} ${H}" class="b-svg ${stale || B.busy ? "stale" : ""}">${isT ? drawTsp(I) : drawMaxcut(I)}</svg>`;
    else canvas = `<div id="b-svg" class="b-svg b-empty">${B.busy ? "building…" : "Set the parameters and press <b>Create</b>."}</div>`;
    const info = B.err ? `<span class="alert bad">${esc(B.err)}</span>`
      : I ? summary(I) + (stale ? ` <span class="badge warn">parameters changed — press Create</span>` : "") : "";
    host.innerHTML = famBar() + `<div class="seg" id="b-mode"><button data-v="maxcut" class="${isT ? "" : "on"}" data-tip="MaxCut: split the nodes into two sides so that the total weight of the edges between them is maximal. One qubit per node.">MaxCut</button><button data-v="tsp" class="${isT ? "on" : ""}" data-tip="TSP: the shortest closed tour through all cities; every pair of cities is connected, cost = distance.">TSP</button></div>
      <div class="row wrap b-ctl">${ctl}<label class="lbl-sm">seed</label><input class="input sm" id="b-seed" type="number" value="${seed}" style="width:76px">
        <button class="btn sm primary" id="b-create" ${B.busy ? "disabled" : ""}>Create</button></div>
      <div class="b-canvas">${canvas}</div><div class="b-info">${info}</div>
      <div class="row" style="gap:8px;margin-top:8px"><button class="btn sm" id="b-add" ${I && !stale && !B.busy ? "" : "disabled"} data-tip="add this instance to the selected problems">Add to problems</button></div>`;
    if (isT) document.getElementById("b-enc").value = B.tsp.enc;
    else { document.getElementById("b-kind").value = B.mc.graph; document.getElementById("b-wmode").value = B.mc.weighted ? "weighted" : "unit"; }
    wire();
  }

  /* ---------------- VQE: molecules and spin chains */
  /* ---------------- VQE: molecules and spin chains */
  function renderVqe(host) {
    if (!B.mols) { host.innerHTML = famBar() + `<div class="empty">loading the molecules…</div>`; wireFam(); fetch("/api/molecules").then((r) => r.json()).then((m) => { B.mols = m; if (!B.mol) { B.mol = "H4"; B.bond = (m.find((x) => x.name === "H4") || m[0]).bond; } render(); }).catch((e) => { host.innerHTML = famBar() + `<div class="alert bad">could not load the molecule list (${esc(e.message)}); is the GUI server running?</div>`; wireFam(); }); return; }
    const isM = B.vqeKind === "molecule";
    let body = "", q = null, spec = null;
    if (isM) {
      const m = B.mols.find((x) => x.name === B.mol) || B.mols[0];
      q = m.qubits;
      body = `<div class="b-mols">${B.mols.map((x) => `<button class="tile sm ${x.name === m.name ? "sel" : ""}" data-mol="${esc(x.name)}" data-tip="${esc(x.name)}: ${x.electrons} electrons in ${x.qubits / 2} spatial orbitals (STO-3G) = ${x.qubits} qubits${x.note ? ". " + esc(x.note) : ""}"><span class="tt"><span class="nm sans">${formula(x.atoms)}${x.name.includes("_full") ? " (all)" : x.name === "LiH" ? " (active)" : ""}</span><span class="tick">✓</span></span><span class="ds">${x.qubits} qubits · ${x.electrons} e⁻ · ${x.bond} Å</span></button>`).join("")}</div>
        <div class="row b-ctl"><label class="lbl-sm" data-tip="distance between neighbouring atoms (Å). Stretching a bond makes the electrons more correlated and the problem harder.">bond length (Å)</label><input class="input sm" id="b-bond" type="number" step="0.05" min="0.3" max="4" value="${B.bond ?? m.bond}" style="width:80px"><button class="btn sm ghost" id="b-bond-def">default ${m.bond}</button>${m.note ? `<span class="hint">${esc(m.note)}</span>` : ""}</div>`;
      spec = { type: "molecule", name: m.name, bond: +(B.bond ?? m.bond) };
    } else {
      q = B.spinN;
      const isT = B.spin === "tfim";
      body = `<div class="row b-ctl"><select class="input sm" id="b-spin" data-tip="TFIM: −Σ ZZ − h Σ X (transverse-field Ising). Heisenberg XXZ: Σ (XX + YY + Δ ZZ). Open chains, one qubit per site."><option value="tfim">transverse-field Ising (TFIM)</option><option value="heisenberg">Heisenberg XXZ</option></select>
        <label class="lbl-sm">sites</label><input class="input sm" id="b-spinn" type="range" min="2" max="22" value="${B.spinN}" style="width:160px"><b>${B.spinN}</b>
        <label class="lbl-sm">${isT ? "field h" : "anisotropy Δ"}</label><input class="input sm" id="b-spinp" type="number" step="0.1" value="${isT ? B.h : B.delta}" style="width:70px"></div>`;
      spec = isT ? { type: "tfim", n: B.spinN, h: +B.h } : { type: "heisenberg", n: B.spinN, delta: +B.delta };
    }
    host.innerHTML = famBar() + `<div class="seg" id="b-vkind"><button data-v="molecule" class="${isM ? "on" : ""}">molecule</button><button data-v="spin" class="${isM ? "" : "on"}">spin chain</button></div>
      ${body}<div class="b-info"><b>${q} qubits</b> (2^${q} = ${(2 ** q).toLocaleString()} amplitudes) · ${devBadge(q)}${q > 26 ? ` <span class="badge warn">too large for the laptop</span>` : ""} <span class="faint">· everything else uses the defaults (HF start, BFGS, …); change them after adding.</span></div>
      <div class="row" style="gap:8px;margin-top:8px"><button class="btn primary sm" id="b-add">Add to problems</button></div>`;
    wireFam();
    document.querySelectorAll("#b-vkind button").forEach((b) => b.onclick = () => { B.vqeKind = b.dataset.v; render(); });
    if (isM) {
      document.querySelectorAll("[data-mol]").forEach((b) => b.onclick = () => { B.mol = b.dataset.mol; B.bond = B.mols.find((x) => x.name === B.mol).bond; render(); });
      document.getElementById("b-bond").onchange = (e) => { B.bond = +e.target.value; render(); };
      document.getElementById("b-bond-def").onclick = () => { B.bond = null; render(); };
    } else {
      document.getElementById("b-spin").value = B.spin;
      document.getElementById("b-spin").onchange = (e) => { B.spin = e.target.value; render(); };
      document.getElementById("b-spinn").oninput = (e) => { B.spinN = +e.target.value; render(); };
      document.getElementById("b-spinp").onchange = (e) => { if (B.spin === "tfim") B.h = +e.target.value; else B.delta = +e.target.value; render(); };
    }
    document.getElementById("b-add").onclick = () => addFn(spec);
  }
  function wireFam() { document.querySelectorAll("[data-fam]").forEach((b) => b.onclick = () => { B.family = b.dataset.fam; B.sel = null; render(); }); }

  /* ---------------- interaction */
  function wire() {
    wireFam();
    const P = B.mode === "tsp" ? B.tsp : B.mc, $ = (id) => document.getElementById(id);
    const upd = () => {  // a parameter changed: mark the picture stale in place (no re-render: the next click must land)
      const I = B.inst[B.mode], stale = I && !same(I.spec, specOf());
      const svg = $("b-svg"); if (svg) svg.classList.toggle("stale", !!stale);
      $("b-add").disabled = !I || stale || B.busy;
      const inf = document.querySelector(".b-info");
      if (inf && I && !B.err) inf.innerHTML = summary(I) + (stale ? ` <span class="badge warn">parameters changed — press Create</span>` : "");
    };
    document.querySelectorAll("#b-mode button").forEach((b) => b.onclick = () => { B.mode = b.dataset.v; B.err = null; render(); });
    $("b-n").onchange = (e) => { P.n = +e.target.value; upd(); };
    $("b-seed").onchange = (e) => { P.seed = +e.target.value; upd(); };
    if (B.mode === "tsp") $("b-enc").onchange = (e) => { B.tsp.enc = e.target.value; render(); };
    else {
      $("b-kind").onchange = (e) => { B.mc.graph = e.target.value; render(); };
      $("b-wmode").onchange = (e) => { B.mc.weighted = e.target.value === "weighted"; upd(); };
      const pr = $("b-p");
      if (pr) { pr.oninput = (e) => { B.mc.p = +e.target.value; $("b-pv").textContent = B.mc.p.toFixed(2); }; pr.onchange = upd; }
    }
    $("b-create").onclick = () => {  // read the fields once more (a typed value may not have fired 'change' yet)
      P.n = +$("b-n").value; P.seed = +$("b-seed").value;
      create();
    };
    $("b-add").onclick = () => { const I = B.inst[B.mode]; if (I) addFn(I.spec); else toast("press Create first", true); };
  }
  window.initBuilder = function (add) { addFn = add; render(); };
})();
