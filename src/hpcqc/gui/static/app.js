/* hpcqc gui: configure → run → watch live → compare. Talks only to the JSON API of hpcqc/gui/server.py. */
"use strict";
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const PALETTE = {
  light: ["#2a6fdb", "#e8710a", "#1a9e77", "#c2398a", "#7a5af8", "#8c6d1f", "#0e8fa6", "#5c6470"],
  dark: ["#5b9bff", "#ff9a45", "#3cc79a", "#e46aaf", "#a08bff", "#c9a24a", "#33b8cf", "#9aa3ad"],
};
const OTHER = { light: "#a3abb5", dark: "#5d6670" };
const api = {
  async get(p) { const r = await fetch(p); const j = await r.json(); if (j && j.error) throw new Error(j.error); return j; },
  async post(p, body) {
    const r = await fetch(p, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const j = await r.json(); if (j && j.error) throw new Error(j.error); return j;
  },
};
const S = {
  cat: null, problems: [], methods: [], fam: null, compat: {}, uid: 0,
  yamlMode: false, device: "auto",
  live: { dir: null, offsets: {}, sigs: {}, sigX: {}, focusPinned: false, runs: {}, order: [], focus: null, hidden: new Set(), step: null, colorBy: "group", metric: "auto", prob: "", jobs: [], dirty: true, extra: [], offX: {}, jobsX: {} },
  sys: { hist: [], last: 0, latest: null },
  results: { sel: new Set(), by: ["problem", "method", "pool"], dirs: [] },
};
const theme = () => document.documentElement.dataset.theme === "dark" ? "dark" : "light";
const fmt = (v) => window.fmtNum(v);
window.toast = toast;
function toast(msg, bad) {
  const t = document.createElement("div"); t.className = "toast" + (bad ? " bad" : ""); t.textContent = msg;
  document.body.appendChild(t); setTimeout(() => t.remove(), bad ? 6000 : 2600);
}
function debounce(f, ms) { let h; return (...a) => { clearTimeout(h); h = setTimeout(() => f(...a), ms); }; }
function fmtT(s) {
  if (s === null || s === undefined) return "?";
  if (s < 90) return s.toFixed(s < 10 ? 1 : 0) + " s";
  if (s < 5400) return (s / 60).toFixed(1) + " min";
  if (s < 172800) return (s / 3600).toFixed(1) + " h";
  return (s / 86400).toFixed(1) + " d";
}

/* ------------------------------------------------------------------ values typed into the forms */
function parseVal(txt) {
  const t = String(txt).trim();
  if (t === "") return undefined;
  if (/^(null|none|~)$/i.test(t)) return null;
  if (/^true$/i.test(t)) return true;
  if (/^false$/i.test(t)) return false;
  if (/^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(t)) return Number(t);
  if (t.startsWith("[") && t.endsWith("]")) {
    const inner = t.slice(1, -1).trim();
    if (!inner) return [];
    const parts = []; let depth = 0, cur = "";
    for (const c of inner) {
      if ("[{".includes(c)) depth++;
      if ("]}".includes(c)) depth--;
      if (c === "," && depth === 0) { parts.push(cur); cur = ""; } else cur += c;
    }
    parts.push(cur);
    return parts.map(parseVal);
  }
  if (t.startsWith("{")) { try { return JSON.parse(t); } catch (e) { /* keep as text */ } }
  if (/^(['"]).*\1$/.test(t)) return t.slice(1, -1);
  return t;
}
function showVal(v) {
  if (v === null || v === undefined) return "";
  if (Array.isArray(v)) return "[" + v.map(showVal).join(", ") + "]";
  if (typeof v === "object") return JSON.stringify(v);
  return String(v);
}
function same(a, b) { return JSON.stringify(a) === JSON.stringify(b); }
function parseSeeds(t) {
  t = String(t || "").trim();
  if (!t) return undefined;
  const m = t.match(/^(\d+)\s*-\s*(\d+)$/);
  if (m) { const out = []; for (let i = +m[1]; i <= +m[2]; i++) out.push(i); return out; }
  return t.replace(/[\[\]]/g, "").split(/[ ,]+/).filter(Boolean).map(Number);
}
function parseKV(t) {
  const out = {};
  String(t || "").split(",").forEach((kv) => {
    const i = kv.indexOf(":") >= 0 ? kv.indexOf(":") : kv.indexOf("=");
    if (i > 0) { const v = parseVal(kv.slice(i + 1)); if (v !== undefined) out[kv.slice(0, i).trim()] = v; }
  });
  return out;
}

/* ================================================================== CONFIGURE: a five-step flow
   1 method → 2 problem → 3 resources → 4 plots & scope → 5 review & run.  A summary on the right shows the choices. */
const STEPS = ["method", "problem", "resources", "scope", "review"];
const KIND_GROUPS = [
  ["", "all"], ["maxcut", "MaxCut"], ["tsp", "TSP"], ["chain", "rings & paths"], ["spin", "spin models"], ["molecule", "molecules"],
];
/* what a method is made for (server: method_task) and the problem groups that go with it */
const TASKS = {
  vqe: { badge: "VQE", long: "VQE type (ground-state energy)", tip: "VQE type: finds the lowest energy of a molecule or a spin model", groups: ["spin", "molecule"] },
  qaoa: { badge: "QAOA", long: "QAOA type (combinatorial)", tip: "QAOA type: combinatorial optimisation (MaxCut, TSP, rings and paths)", groups: ["maxcut", "tsp", "chain"] },
  general: { badge: "VQE · QAOA", long: "general (both kinds of problem)", tip: "general: a thesis variant or a control, meant for both kinds of problem", groups: ["maxcut", "tsp", "chain", "spin", "molecule"] },
};
const taskOf = (m) => TASKS[(m && m.task) || "general"] || TASKS.general;
const GROUP_DESC = {
  maxcut: "split the nodes of a graph in two so that the cut edges weigh as much as possible · quality: ratio r",
  tsp: "the shortest round trip through all cities · quality: ratio r and P(valid tour)",
  chain: "MaxCut on a ring or a line: the optimum and the Lie algebra are known exactly",
  spin: "the lowest energy of interacting spins (Hubbard: electrons on a lattice) · quality: |E − E₀|",
  molecule: "the ground-state energy of a small molecule · quality: |E − E₀|, chemical accuracy 1.6 mHa",
};
const groupOfType = (t) => ({ maxcut: "maxcut", tsp: "tsp", ring: "chain", path: "chain", tfim: "spin", heisenberg: "spin", hubbard: "spin", molecule: "molecule" }[t] || t);
const CHART_NEEDS = { dla: "c-dla", rank: "c-rank" };

/* a short name of a problem spec for messages: "H8 molecule", "10-site Heisenberg chain", "12-city TSP", ... */
function describeSpec(spec) {
  const t = spec.type || (spec.preset ? "preset" : "problem");
  if (t === "preset") return `preset ${spec.preset}`;
  if (t === "molecule") return `${spec.name || "molecule"} molecule${spec.bond ? ` (bond ${spec.bond} Å)` : ""}`;
  if (t === "tsp") return `${spec.coords ? spec.coords.length : spec.cities}-city TSP`;
  if (t === "maxcut") return `${spec.n}-node MaxCut`;
  if (t === "ring" || t === "path") return `${spec.n}-node ${t}`;
  if (t === "tfim" || t === "heisenberg" || t === "hubbard") return `${spec.n || spec.sites || ""}-site ${t === "tfim" ? "transverse-field Ising" : t[0].toUpperCase() + t.slice(1)} chain`.replace(/^-/, "");
  return t;
}
async function initConfigure() {
  S.cat = await api.get("/api/catalog");
  S.w = { step: 0, pfilter: "" };
  const saved = JSON.parse(localStorage.getItem("hpcqc-scope") || "null");
  S.scope = { charts: new Set(saved && saved.charts ? saved.charts : CHARTS.map((c) => c.id)), metric: (saved && saved.metric) || "auto" };
  // method step
  $("#m-task").innerHTML = [["", "any problem"], ["vqe", "molecules & spins (VQE)"], ["qaoa", "MaxCut & TSP (QAOA)"]].map(([k, v]) => `<button data-t="${k}" class="${k === "" ? "on" : ""}">${v}</button>`).join("");
  $$("#m-task button").forEach((c) => c.onclick = () => { S.mtask = c.dataset.t || null; $$("#m-task button").forEach((x) => x.classList.toggle("on", x === c)); renderMethodList(); });
  $("#m-fams").innerHTML = `<button data-f="" class="on">all</button>` + Object.entries(S.cat.families).map(([k, v]) => `<button data-f="${k}" title="${esc(v)}">${esc(v.split(/[(:]/)[0].trim())}</button>`).join("");
  $$("#m-fams button").forEach((c) => c.onclick = () => { S.fam = c.dataset.f || null; $$("#m-fams button").forEach((x) => x.classList.toggle("on", x === c)); renderMethodList(); });
  $("#m-search").oninput = renderMethodList;
  $("#m-variants").onchange = renderMethodList;
  // problem step
  $("#p-search").oninput = renderPresets;
  $("#p-all").onchange = renderPresets;
  $("#p-type").innerHTML = `<option value="">problem type…</option>` + Object.keys(S.cat.problem_types).map((t) => `<option>${t}</option>`).join("");
  $("#p-add-custom").onclick = () => { const t = $("#p-type").value; if (t) addProblem({ type: t }); };
  if (window.initBuilder) initBuilder((spec) => { addProblem(spec); S.problems[S.problems.length - 1].open = false; renderProblems(); toast(`added ${describeSpec(spec)} to the problems`); });
  // resources step
  $("#c-seeds").innerHTML = [...S.cat.seeds_policies, "null"].map((s) => `<option value="${s}" ${s === "learn" ? "selected" : ""}>${s === "null" ? "none (no check)" : s}</option>`).join("");
  $("#c-opt").innerHTML = S.cat.optimizers.map((o) => `<option ${o === "bfgs" ? "selected" : ""}>${o}</option>`).join("");
  $("#c-opt-args").value = "gtol: 1e-5, maxiter: 500";
  $$("#c-device button").forEach((b) => b.onclick = () => { S.device = b.dataset.v; $$("#c-device button").forEach((x) => x.classList.toggle("on", x === b)); changed(); });
  $("#c-seq").onchange = changed;
  $("#c-jobs").oninput = () => { S.jobsTouched = true; $("#c-jobs-v").textContent = $("#c-jobs").value; changed(); };
  // scope step
  renderChartPick(); applyScopeToLive(); S.live.metric = S.scope.metric;
  $$("#s-metric button").forEach((b) => { b.classList.toggle("on", b.dataset.v === S.scope.metric); b.onclick = () => { S.scope.metric = b.dataset.v; $$("#s-metric button").forEach((x) => x.classList.toggle("on", x === b)); saveScope(); changed(); }; });
  $("#c-dla").addEventListener("change", () => { if ($("#c-dla").checked) S.scope.charts.add("dla"); else S.scope.charts.delete("dla"); renderChartPick(); saveScope(); });
  $("#c-rank").addEventListener("change", () => { if (!$("#c-rank").checked) S.scope.charts.delete("rank"); renderChartPick(); saveScope(); });
  // everything typed anywhere in the flow updates the summary and the YAML
  $$("#view-configure input, #view-configure select").forEach((e) => { if (!e.closest("#p-selected, #m-selected")) e.addEventListener("input", changed); });
  // navigation
  $$("#w-steps li").forEach((li) => li.onclick = () => goStep(+li.dataset.s));
  $("#w-back").onclick = () => goStep(S.w.step - 1);
  $("#w-next").onclick = () => goStep(S.w.step + 1);
  $("#w-reset").onclick = () => { if (!confirm("Clear all choices?")) return; S.methods = []; S.problems = []; S.compat = {}; renderMethodList(); renderMethods(); renderPresets(); renderProblems(); goStep(0); };
  $("#btn-run").onclick = run;
  $("#y-edit").onclick = toggleYaml;
  $("#y-load").onchange = loadConfigFile;
  const cfgs = await api.get("/api/configs");
  $("#y-load").innerHTML = `<option value="">load a saved config…</option>` + cfgs.map((c) => `<option>${esc(c.path)}</option>`).join("");
  renderMethodList(); renderMethods(); renderProblems(); goStep(0);
  api.get("/api/presets").then((r) => { S.presetCompat = r; renderPresets(); renderSummary(); }).catch((e) => toast("could not check the presets: " + e.message, true));
}

/* ---------------------------------------------------------------- navigation */
function stepBlock(i) {
  if (i >= 1 && !S.methods.length) return "pick a method first";
  if (i >= 2 && !S.problems.length) return "pick a problem first";
  return "";
}
function goStep(i) {
  i = Math.max(0, Math.min(STEPS.length - 1, i));
  const why = stepBlock(i);
  if (why) { toast(why, true); return; }
  S.w.step = i;
  $$(".wz-page").forEach((p) => p.classList.toggle("hidden", +p.dataset.p !== i));
  $$("#w-steps li").forEach((li) => { const s = +li.dataset.s; li.classList.toggle("on", s === i); li.classList.toggle("done", s < i); li.classList.toggle("locked", !!stepBlock(s)); });
  $("#w-back").disabled = i === 0;
  $("#w-next").classList.toggle("hidden", i === STEPS.length - 1);
  $("#btn-run").classList.toggle("hidden", i !== STEPS.length - 1);
  if (i === 1) renderPresets();
  if (i === 2) renderMachineHint();
  if (i >= 2) estimate();
  if (i === 4) validate();
  updateNext();
  window.scrollTo({ top: 0, behavior: "smooth" });
}
function updateNext() {
  const why = stepBlock(S.w.step + 1);
  $("#w-next").disabled = !!why;
  $("#w-why").textContent = why;
  $$("#w-steps li").forEach((li) => li.classList.toggle("locked", !!stepBlock(+li.dataset.s)));
}

/* ---------------------------------------------------------------- step 1: method */
function methodFits(name) {
  // does the method run on every selected problem?
  const maps = S.problems.map(problemCompat).filter(Boolean);
  if (!maps.length) return { ok: true };
  const bad = maps.filter((m) => !m.ok.includes(name));
  if (!bad.length) return { ok: true };
  return { ok: bad.length < maps.length, partial: bad.length < maps.length, why: (bad[0].why || {})[name] || "does not run on a selected problem" };
}
function renderMethodList() {
  const q = $("#m-search").value.toLowerCase();
  const variants = $("#m-variants").checked;
  const selected = new Set(S.methods.map((m) => m.name));
  let html = "", lastFam = null, n = 0;
  for (const m of S.cat.methods) {
    if (S.fam && String(m.family) !== S.fam) continue;
    if (S.mtask && m.task !== S.mtask && m.task !== "general" && !selected.has(m.name)) continue;
    if (m.variant && !variants && !q && !selected.has(m.name)) continue;  // a search finds variants too
    if (q && !(m.name + " " + m.doc + " " + m.reference).toLowerCase().includes(q)) continue;
    if (m.family !== lastFam) { html += `<div class="tile-sep">${esc(S.cat.families[m.family] || "")}</div>`; lastFam = m.family; }
    n++;
    const fit = methodFits(m.name);
    html += `<button class="tile ${selected.has(m.name) ? "sel" : ""} ${fit.ok ? "" : "dim"}" data-m="${m.name}" title="${esc(fit.ok ? m.doc : fit.why)}">
      <span class="tt"><span class="nm">${esc(m.name)}</span>${m.variant ? `<span class="badge var">variant</span>` : ""}<span class="tick">✓</span></span>
      <span class="ds">${esc(m.doc)}</span><span class="rf row"><span>${esc(m.reference)}</span><span class="spacer"></span><span class="badge t-${m.task}" title="${esc(taskOf(m).tip)}">${taskOf(m).badge}</span></span></button>`;
  }
  $("#m-list").innerHTML = html || `<div class="empty">no method matches</div>`;
  $$("#m-list .tile").forEach((e) => e.onclick = () => toggleMethod(e.dataset.m));
}
function toggleMethod(name) {
  const i = S.methods.findIndex((m) => m.name === name);
  if (i >= 0) S.methods.splice(i, 1);
  else S.methods.push({ uid: ++S.uid, name, meta: S.cat.methods.find((m) => m.name === name), edits: {}, seeds: "", label: "", level: 0 });
  renderMethods(); renderMethodList(); changed();
}
const ESSENTIAL = new Set(["pool", "select", "p_max", "eps", "p", "layers", "dt", "gamma0", "seed", "step_rule", "prune", "reopt", "angle_rule", "geo_inner", "geo_stop", "stop_err", "n_layers", "drivers", "init", "stop_rule"]);
function shownParams(m) {
  const P = m.meta.params;
  if (m.level === 2) return P;
  if (m.level === 1) return P.filter((p) => p.relevant || p.name in m.edits);
  return P.filter((p) => p.own || p.name in m.edits || (p.relevant && ESSENTIAL.has(p.name)));
}
function renderMethods() {
  if (!S.methods.length) { $("#m-selected").innerHTML = ""; updateNext(); return; }
  $("#m-selected").innerHTML = `<div class="group-title">Settings of the selected method${S.methods.length > 1 ? "s" : ""} <span class="faint" style="text-transform:none;letter-spacing:0;font-weight:500">— defaults are the published ones; a list such as <code>[city, pos]</code> sweeps a value</span></div>` + S.methods.map((m) => {
    m.level = m.level || 0;
    const ps = shownParams(m);
    const nRel = m.meta.params.filter((p) => p.relevant || p.name in m.edits).length;
    const nAll = m.meta.params.length;
    const rows = ps.map((p) => {
      const v = p.name in m.edits ? m.edits[p.name] : p.default;
      return `<label title="${p.own ? "set by this method" : "class default"}">${p.own ? `<span class="own"></span>` : ""}${esc(p.name)}</label>
        <input class="input ${p.name in m.edits ? "changed" : ""}" data-u="${m.uid}" data-k="${esc(p.name)}" data-def="${esc(showVal(p.default))}" value="${esc(showVal(v))}" placeholder="null">`;
    }).join("");
    const more = m.level === 0 && nRel > ps.length ? `<button class="btn sm ghost" data-lv="${m.uid}:1">+ ${nRel - ps.length} more</button>` : "";
    const all = m.level < 2 && nAll > Math.max(nRel, ps.length) ? `<button class="btn sm ghost" data-lv="${m.uid}:2">+ ${nAll - Math.max(nRel, ps.length)} unused by its rules</button>` : "";
    const less = m.level > 0 ? `<button class="btn sm ghost" data-lv="${m.uid}:0">fewer</button>` : "";
    return `<div class="sel-card"><div class="h"><span class="nm">${m.name}</span><span class="badge fam">${esc(S.cat.families[m.meta.family] || "")}</span>
      <span class="faint" style="font-size:11.5px">${esc(m.meta.reference)}</span><div class="spacer"></div>
      <button class="btn sm ghost" data-ex="${m.name}">how it works</button><button class="btn sm ghost" data-del="${m.name}" title="remove">✕</button></div>
      <div class="b">${m.meta.look_for ? `<div class="hint" style="margin-bottom:8px">Look for: ${esc(m.meta.look_for)}</div>` : ""}
      <button class="btn sm ghost" data-adv="${m.uid}" data-tip="The method runs with its paper's settings unless you change them here.">${m.open ? "▾ hide advanced settings" : `▸ advanced settings${Object.keys(m.edits).length ? ` (${Object.keys(m.edits).length} changed)` : " — paper defaults"}`}</button>
      ${m.open ? `<div class="params two" style="margin-top:6px">${rows}
        <label>seeds</label><input class="input" data-u="${m.uid}" data-x="seeds" value="${esc(m.seeds)}" placeholder="as in Resources">
        <label>label</label><input class="input" data-u="${m.uid}" data-x="label" value="${esc(m.label)}" placeholder="optional name"></div>
      <div class="row wrap" style="margin-top:4px">${more}${all}${less}</div>` : ""}</div></div>`;
  }).join("");
  $$("#m-selected [data-del]").forEach((b) => b.onclick = () => toggleMethod(b.dataset.del));
  $$("#m-selected [data-adv]").forEach((b) => b.onclick = () => { const m = S.methods.find((x) => x.uid == b.dataset.adv); m.open = !m.open; renderMethods(); });
  $$("#m-selected [data-lv]").forEach((b) => b.onclick = () => { const [u, lv] = b.dataset.lv.split(":"); S.methods.find((x) => x.uid == u).level = +lv; renderMethods(); });
  $$("#m-selected [data-ex]").forEach((b) => b.onclick = () => explain(b.dataset.ex));
  $$("#m-selected input[data-u]").forEach((inp) => inp.onchange = () => {
    const m = S.methods.find((x) => x.uid == inp.dataset.u);
    if (inp.dataset.x) { m[inp.dataset.x] = inp.value.trim(); changed(); return; }
    const v = parseVal(inp.value);
    const def = m.meta.params.find((p) => p.name === inp.dataset.k).default;
    if (v === undefined && def !== null) { delete m.edits[inp.dataset.k]; inp.value = showVal(def); }
    else if (same(v === undefined ? null : v, def)) delete m.edits[inp.dataset.k];
    else m.edits[inp.dataset.k] = v === undefined ? null : v;
    inp.classList.toggle("changed", inp.dataset.k in m.edits);
    changed();
  });
  updateNext();
}
async function explain(name) {
  openDrawer(`how ${name} works`, `<div class="empty">loading…</div>`);
  try { const r = await api.get(`/api/explain?method=${encodeURIComponent(name)}`); $("#drawer-body").innerHTML = `<pre>${esc(r.text)}</pre>`; }
  catch (e) { $("#drawer-body").innerHTML = `<div class="alert bad">${esc(e.message)}</div>`; }
}

/* ---------------------------------------------------------------- right-click on a method: paper, summary, how it works */
async function methodPanel(name, tab) {
  openDrawer(name, `<div class="empty">loading…</div>`, "method");
  let m;
  try { m = await api.get(`/api/method_info?method=${encodeURIComponent(name)}`); }
  catch (e) { $("#drawer-body").innerHTML = `<div class="alert bad">${esc(e.message)}</div>`; return; }
  const P = m.paper || {};
  const au = (P.authors || "").split(" and ");
  const cite = P.title ? `<b>${esc(P.title)}</b><br><span class="faint">${esc(au.slice(0, 4).join(", "))}${au.length > 4 ? " et al." : ""} · ${esc(P.journal || "")} ${esc(P.year || "")}</span>` : `<b>${esc(m.reference)}</b>`;
  const links = [P.pdf_url ? `<a class="btn sm" href="${P.pdf_url}" target="_blank" data-tip="open the PDF from the Thesis Papers folder in a new tab">open PDF in a new tab</a>` : "",
    P.arxiv_url ? `<a class="btn sm ghost" href="${P.arxiv_url}" target="_blank" data-tip="the paper's arXiv page">arXiv ${esc(P.arxiv)}</a>` : "",
    !P.arxiv_url && !P.pdf_url ? `<a class="btn sm ghost" href="${P.search_url}" target="_blank">search the paper</a>` : ""].join(" ");
  const tabs = {
    summary: `<div class="mp-doc">${esc(m.doc)}</div>
      <dl class="facts"><dt>family</dt><dd>${esc(m.family_name)}</dd><dt>paper</dt><dd>${cite}</dd>
      <dt>runs on</dt><dd>${esc(m.applies.join(", "))}${m.needs.length ? ` <span class="faint">(needs ${esc(m.needs.join(", "))})</span>` : ""}</dd>
      <dt>code</dt><dd>${esc(m.code_source)}</dd>
      ${m.demo.problem ? `<dt>try it on</dt><dd>${esc(m.demo.problem)}${m.demo.look_for ? ` — look for: ${esc(m.demo.look_for)}` : ""}</dd>` : ""}
      ${m.variant ? `<dt>variant</dt><dd>the same loop as its base method with a different pool or rule</dd>` : ""}</dl>
      ${m.how.length ? `<div class="pv-h">In one paragraph</div><p>${esc(m.how[0].text.split(/\n\s*\n/)[0])}</p>` : ""}
      ${m.related.length ? `<div class="pv-h">Related methods (right-click to open)</div>${m.related.map((r) => `<div class="mp-rel" data-method="${esc(r.name)}"><span class="mono">${esc(r.name)}</span> <span class="faint">${esc(r.doc)}</span></div>`).join("")}` : ""}`,
    how: m.how.map((h) => `<div class="pv-h">${esc(h.h)}</div><pre class="mp-pre">${esc(h.text)}</pre>`).join("") + `<p class="hint">Assembled from the docstrings of the code that runs this method, so it cannot drift from what runs. Equations and sections refer to the paper.</p>`,
    params: `<table class="tbl"><tr><th>parameter</th><th>default</th><th></th></tr>${m.params.map((p) => `<tr><td class="mono">${esc(p.name)}</td><td class="mono">${esc(typeof p.value === "object" ? JSON.stringify(p.value) : String(p.value))}</td><td>${p.own ? `<span class="badge acc" data-tip="this method sets this value (its paper's setting)">set by method</span>` : ""}</td></tr>`).join("")}</table>${m.params_hidden ? `<p class="hint">${m.params_hidden} parameters of rules this method does not use are hidden.</p>` : ""}<p class="hint">Change any of them per method in step 1 of “New experiment”, or with params: in a config.</p>`,
    paper: `${cite}<div style="margin:8px 0">${links}</div>${P.pdf_url ? `<iframe class="mp-pdf" src="${P.pdf_url}#view=FitH"></iframe>` : `<p class="hint">No local PDF of this paper in the Thesis Papers folder${P.arxiv_url ? "; the arXiv link opens it." : "."}</p>`}`,
    code: `<dl class="facts"><dt>source</dt><dd>${esc(m.code_source)}</dd><dt>class</dt><dd class="mono">${esc(m.code.class)}</dd><dt>file</dt><dd class="mono">${esc(m.code.file)}</dd></dl>
      <p class="hint">Run it alone: <code>hpcqc try ${esc(m.name)}${m.demo.problem ? " --problem " + esc(m.demo.problem) : ""} -vv</code> (teaching mode); full text: <code>hpcqc explain ${esc(m.name)}</code>.</p>`,
  };
  const names = { summary: "Summary", paper: "Paper", how: "How it works", params: "Parameters", code: "Code" };
  const show = (t) => {
    $("#drawer-body").innerHTML = `<div class="seg mp-tabs">${Object.keys(names).map((k) => `<button data-t="${k}" class="${k === t ? "on" : ""}">${names[k]}</button>`).join("")}</div><div class="mp-body">${tabs[t]}</div>`;
    $$(".mp-tabs button").forEach((b) => b.onclick = () => show(b.dataset.t));
  };
  $("#drawer-title").textContent = `${m.name} · ${m.reference}`;
  show(tab || "summary");
}
function methodMenu(ev, name) {
  ev.preventDefault();
  let menu = $("#ctx-menu");
  if (!menu) {
    menu = document.createElement("div"); menu.id = "ctx-menu"; menu.className = "ctx-menu hidden"; document.body.appendChild(menu);
    document.addEventListener("click", () => menu.classList.add("hidden"));
    document.addEventListener("scroll", () => menu.classList.add("hidden"), true);
  }
  menu.innerHTML = `<div class="ctx-h mono">${esc(name)}</div>` + [["paper", "Paper"], ["summary", "Summary"], ["how", "How it works"], ["params", "Parameters"], ["code", "Code"]].map(([k, t]) => `<button data-t="${k}">${t}</button>`).join("");
  menu.classList.remove("hidden");
  menu.style.left = Math.min(ev.clientX, innerWidth - 190) + "px"; menu.style.top = Math.min(ev.clientY, innerHeight - 220) + "px";
  $$("button", menu).forEach((b) => b.onclick = (e) => { e.stopPropagation(); menu.classList.add("hidden"); methodPanel(name, b.dataset.t); });
}
// right-click on anything that names a method: method tiles, selected-method cards, runs in Live, related lists
document.addEventListener("contextmenu", (ev) => {
  const el = ev.target.closest("[data-m], [data-method], [data-ex], .run-row");
  if (!el) return;
  let name = el.dataset.m || el.dataset.method || el.dataset.ex;
  if (!name && el.classList.contains("run-row")) { const r = S.live.runs[el.dataset.r]; name = r && r.header && r.header.method && r.header.method.name; }
  if (!name || !S.cat || !S.cat.methods.some((m) => m.name === name)) return;
  methodMenu(ev, name);
});

/* ---------------------------------------------------------------- step 2: problem */
function presetFit(k) {
  const pc = S.presetCompat && S.presetCompat[k];
  if (!pc) return { ok: true, unknown: true };
  const bad = S.methods.filter((m) => !pc.ok.includes(m.name));
  return bad.length ? { ok: false, why: pc.why[bad[0].name] || `${bad[0].name} does not run on it` } : { ok: true };
}
function problemCompat(p) {
  if (p.spec.preset && !Object.keys(p.edits).length && S.presetCompat) return S.presetCompat[p.spec.preset];
  const m = S.compat[p.uid];
  return m ? { ok: Object.keys(m).filter((k) => m[k].ok), why: Object.fromEntries(Object.entries(m).map(([k, v]) => [k, v.why])) } : null;
}
const SUBSCRIPT = "₀₁₂₃₄₅₆₇₈₉";
function presetTitle(p) {
  const n = p.n || p.sites, drv = p.start === "driver" ? " · FQA start" : "";
  if (p.type === "maxcut") return `MaxCut · ${n} nodes${p.weighted ? "" : ", unweighted"}`;
  if (p.type === "tsp") return `TSP · ${p.cities} cities, ${{ feasible: "tours", onehot_penalty: "one-hot", onehot_ring_xy: "one-hot XY" }[p.encoding] || p.encoding}`;
  if (p.type === "ring" || p.type === "path") return `${p.type === "ring" ? "Ring" : "Path"} · ${n} nodes${p.weighted ? ", weighted" : ""}`;
  if (p.type === "tfim") return `Transverse-field Ising · ${n} spins`;
  if (p.type === "heisenberg") return `Heisenberg XXZ · ${n} spins`;
  if (p.type === "hubbard") return `Fermi–Hubbard ${p.nx}×${p.ny}${drv}`;
  if (p.type === "molecule") {
    const raw = String(p.name || p.preset), nm = raw.replace(/_(full|cas)$/, "").replace(/\d/g, (d) => SUBSCRIPT[d]);
    const base = /^H[₄₆₈]$/.test(nm) ? `${nm} chain` : raw === "N2_cas" ? "N₂ triple bond" : raw === "H2O" ? "H₂O (water)" : nm;
    return base + (/_full$/.test(p.preset) ? " · all orbitals" : "") + (/_stretched$/.test(p.preset) ? " · stretched" : "") + drv;
  }
  return p.preset;
}
function presetLine(p, info) {
  const bits = [];
  if (p.type === "tsp" && p.encoding === "feasible") bits.push(info && info.d ? `${info.d} valid tours` : "valid tours only");
  else if (info && info.n) bits.push(`${info.n} qubits`);
  if (p.type === "tsp") bits.push({ feasible: "only valid tours simulated", onehot_penalty: "one-hot qubits + penalty", onehot_ring_xy: "one-hot qubits, XY mixer" }[p.encoding] || p.encoding);
  else if (p.type === "maxcut") bits.push(`${p.weighted ? "weighted" : "unweighted"} ${p.graph === "3regular" ? "3-regular" : p.graph} graph`);
  else if (p.type === "molecule") {
    bits.push(`bond ${p.bond} Å${p.name === "N2_cas" ? ", 6 electrons in 6 orbitals" : ""}${p.start ? ", starts in the driver ground state (for FQA)" : ""}`);
    if (info && info.HF_weight !== undefined && info.HF_weight !== null) bits.push(correlation(info.HF_weight));
  }
  else if (p.type === "hubbard") bits.push(p.start ? "starts in the driver ground state (for FQA)" : "half filling");
  else if (p.type === "tfim") bits.push(`field h = ${p.h}`);
  else if (p.type === "heisenberg") bits.push(`anisotropy Δ = ${p.delta}`);
  else if (p.weighted !== undefined) bits.push(p.weighted ? "weighted" : "unweighted");
  return bits.join(" · ");
}
/* how hard a molecule is for growth from Hartree-Fock: the weight of the HF determinant in the exact ground state */
function correlation(w) {
  return `${w >= 0.9 ? "weakly" : w >= 0.6 ? "moderately" : "strongly"} correlated (HF weight ${w.toFixed(2)})`;
}
/* the problem groups the selected methods are made for (null: no method yet = all) */
function homeGroups() {
  if (!S.methods.length) return null;
  const g = new Set();
  S.methods.forEach((m) => taskOf(m.meta).groups.forEach((x) => g.add(x)));
  return g;
}
const groupLabel = (g) => (KIND_GROUPS.find((x) => x[0] === g) || [g, g])[1];
function problemLead(shown, all, hidCant) {
  if (!S.methods.length) return "Pick a method first: the problems are then filtered to what it is made for.";
  const by = {};
  S.methods.forEach((m) => (by[m.meta.task || "general"] = by[m.meta.task || "general"] || []).push(m.name));
  const parts = Object.entries(by).map(([t, ns]) => `${ns.map((n) => `<b class="mono">${esc(n)}</b>`).join(", ")} ${ns.length > 1 ? "are" : "is"} ${TASKS[t].long}`);
  if (all) return parts.join("; ") + ". Showing every problem: dimmed ones are of the other type or cannot run.";
  const g = shown.length ? `, so these problems are shown: ${shown.map(groupLabel).join(", ")}.` : ": no problem fits all of them.";
  return parts.join("; ") + g + (S.methods.length > 1 && hidCant ? " Every selected method must run on a problem, so problems one of them cannot run on are left out." : "");
}
function renderPresets() {
  if (!S.cat) return;
  const q = ($("#p-search").value || "").toLowerCase(), all = $("#p-all").checked;
  const sel = new Set(S.problems.filter((p) => p.spec.preset).map((p) => p.spec.preset));
  const home = homeGroups();
  const demos = new Map();  // preset -> the selected methods whose example problem it is
  S.methods.forEach((m) => { const d = m.meta.demo_problem; if (d) demos.set(d, [...(demos.get(d) || []), m.name]); });
  // 1. what passes the method filter (type + can run); the group chips count these
  const order = S.cat.presets.slice().sort((a, b) => KIND_GROUPS.findIndex((g) => g[0] === groupOfType(a.type)) - KIND_GROUPS.findIndex((g) => g[0] === groupOfType(b.type)));
  const vis = [], counts = {};
  let hidType = 0, hidCant = 0;
  for (const p of order) {
    const g = groupOfType(p.type), fit = presetFit(p.preset), isHome = !home || home.has(g);
    if (!all && !sel.has(p.preset)) {
      if (!fit.ok) { hidCant++; continue; }
      if (!isHome) { hidType++; continue; }
    }
    vis.push({ p, g, fit, isHome });
    counts[g] = (counts[g] || 0) + 1;
  }
  if (S.w.pfilter && !counts[S.w.pfilter]) S.w.pfilter = "";
  $("#p-lead").innerHTML = problemLead(KIND_GROUPS.map((x) => x[0]).filter((k) => counts[k]), all, hidCant);
  $("#p-kinds").innerHTML = KIND_GROUPS.filter(([k]) => !k || counts[k]).map(([k, v]) => `<button data-k="${k}" class="${k === S.w.pfilter ? "on" : ""}">${v} <span class="cnt">${k ? counts[k] : vis.length}</span></button>`).join("");
  $$("#p-kinds button").forEach((b) => b.onclick = () => { S.w.pfilter = b.dataset.k; renderPresets(); });
  // 2. the tiles: group chip + search
  let html = "", last = null;
  for (const { p, g, fit, isHome } of vis) {
    if (S.w.pfilter && g !== S.w.pfilter) continue;
    if (q && !(p.preset + " " + p.type + " " + (p.name || "") + " " + presetTitle(p) + " " + (p.encoding || "")).toLowerCase().includes(q)) continue;
    if (g !== last) { html += `<div class="tile-sep">${esc(groupLabel(g))}<span class="sep-d">${esc(GROUP_DESC[g] || "")}</span></div>`; last = g; }
    const info = S.presetCompat && S.presetCompat[p.preset] ? S.presetCompat[p.preset].info : null;
    const star = demos.get(p.preset);
    const why = !fit.ok ? fit.why : !isHome ? "another type of problem than the selected method(s) are made for: it runs, but was not what the method was designed for" : presetDesc(p);
    const e0 = info && info.E0 !== undefined && info.E0 !== null ? ` · E₀ = ${fmt(info.E0)}` : "";
    html += `<button class="tile sm ${sel.has(p.preset) ? "sel" : ""} ${!fit.ok ? "dim" : !isHome ? "off" : ""}" data-p="${esc(p.preset)}" title="${esc(why)}">
      <span class="tt"><span class="nm sans">${esc(presetTitle(p))}</span>${info && info.HF_weight != null && info.HF_weight < 0.6 ? `<span class="badge warn" title="strongly correlated: the Hartree-Fock determinant is less than 60 % of the exact ground state, so growth from HF needs many steps">hard</span>` : ""}${star ? `<span class="badge acc" title="${esc("the example problem of " + star.join(", "))}">★ example</span>` : ""}<span class="tick">✓</span></span>
      <span class="ds">${esc(presetLine(p, info))}</span>
      <span class="rf"><span class="mono">${esc(p.preset)}</span>${e0}${!fit.ok ? ` · <b class="bad-t">cannot run</b>` : !isHome ? ` · <b class="warn-t">other type</b>` : ""}</span></button>`;
  }
  if (!all && (hidType || hidCant)) {
    const bits = [hidType ? `${hidType} of another type` : "", hidCant ? `${hidCant} that a selected method cannot run on` : ""].filter(Boolean).join(" and ");
    html += `<div class="hint" style="grid-column:1/-1">${bits} hidden. <a href="#" id="p-showall">Show all problems</a></div>`;
  }
  $("#p-presets").innerHTML = html || `<div class="empty">no problem matches${S.presetCompat ? "" : " (still checking which problems fit…)"}</div>`;
  const sa = $("#p-showall"); if (sa) sa.onclick = (e) => { e.preventDefault(); $("#p-all").checked = true; renderPresets(); };
  $$("#p-presets .tile").forEach((c) => c.onclick = () => {
    const i = S.problems.findIndex((p) => p.spec.preset === c.dataset.p);
    if (i >= 0) { S.problems.splice(i, 1); renderProblems(); renderPresets(); renderMethodList(); changed(); } else addProblem({ preset: c.dataset.p });
  });
  // the builder offers the matching kind (VQE / QAOA) unless "show all"
  if (window.builderTasks) {
    const fams = all || !home ? null : [...new Set([...home].map((g) => (g === "spin" || g === "molecule" ? "vqe" : "qaoa")))];
    window.builderTasks(fams);
  }
}
function presetDesc(p) { return Object.entries(p).filter(([k]) => k !== "preset").map(([k, v]) => `${k}: ${showVal(v)}`).join(", "); }
function addProblem(spec) {
  const p = { uid: ++S.uid, spec, edits: {}, info: null, open: !spec.preset };
  S.problems.push(p);
  renderProblems(); renderPresets(); changed();
  if (!spec.preset) fetchCompat(p);
}
async function fetchCompat(p) {
  p.info = { loading: true }; renderProblems();
  try { const r = await api.post("/api/compat", { problem: problemSpec(p) }); p.info = r.problem; S.compat[p.uid] = r.methods; }
  catch (e) { p.info = { error: e.message }; delete S.compat[p.uid]; }
  renderProblems(); renderMethodList(); renderSummary();
}
const fetchCompatD = debounce(fetchCompat, 500);
function problemSpec(p) {
  const out = Object.assign({}, p.spec);
  for (const [k, v] of Object.entries(p.edits)) if (v !== undefined) out[k] = v;
  return out;
}
function problemFields(p) {
  if (p.spec.preset) {
    const pr = S.cat.presets.find((x) => x.preset === p.spec.preset) || {};
    const allowed = (S.cat.problem_types[pr.type] || []).map((f) => f.name).filter((k) => k !== "name" || pr.type === "molecule"); // `name` is a label, except for molecules (which molecule)
    return allowed.map((k) => ({ name: k, value: k in pr ? pr[k] : (S.cat.problem_types[pr.type].find((f) => f.name === k) || {}).default }));
  }
  // builder instances: the placed cities / graph are fixed (edit them in the builder), the rest stays editable
  const placed = new Set(["coords", "edges", "pos"].filter((k) => p.spec[k] !== undefined && p.spec[k] !== null));
  return (S.cat.problem_types[p.spec.type] || []).filter((f) => (f.name !== "name" || p.spec.type === "molecule") && !placed.has(f.name) && !(placed.size && f.name === (p.spec.type === "tsp" ? "cities" : "n")))
    .map((f) => ({ name: f.name, value: f.name in p.spec ? p.spec[f.name] : f.default }));
}
function renderProblems() {
  if (!S.problems.length) { $("#p-selected").innerHTML = ""; updateNext(); renderSummary(); return; }
  $("#p-selected").innerHTML = `<div class="group-title">Selected problems <span class="faint" style="text-transform:none;letter-spacing:0;font-weight:500">— change a field to vary size or seed; a list such as <code>[9000, 9001]</code> makes several instances</span></div>` + S.problems.map((p) => {
    const pc = problemCompat(p), i = (p.spec.preset && S.presetCompat && S.presetCompat[p.spec.preset] && !Object.keys(p.edits).length) ? S.presetCompat[p.spec.preset].info : (p.info || {});
    const bad = pc ? S.methods.filter((m) => !pc.ok.includes(m.name)) : [];
    const meta = i.loading ? `<span class="faint">building…</span>` : i.error ? `<span class="badge bad" title="${esc(i.error)}">error</span>` :
      `${i.n ? `<span class="faint">${i.n} qubits</span>` : ""}${i.d ? `<span class="faint">dim ${i.d}</span>` : ""}${i.E0 !== undefined && i.E0 !== null ? `<span class="faint">E₀ = ${fmt(i.E0)}</span>` : ""}`;
    const fields = problemFields(p).map((f) => {
      const v = f.name in p.edits ? p.edits[f.name] : f.value;
      return `<label>${esc(f.name)}</label><input class="input ${f.name in p.edits ? "changed" : ""}" data-u="${p.uid}" data-k="${esc(f.name)}" data-def="${esc(showVal(f.value))}" value="${esc(showVal(v))}">`;
    }).join("");
    return `<div class="sel-card"><div class="h"><span class="nm">${esc(p.spec.preset || p.spec.type)}</span>${p.spec.preset ? "" : `<span class="badge var">custom</span>`}<span class="row" style="gap:8px">${meta}</span>
      ${bad.length ? `<span class="badge bad" title="${esc(bad.map((m) => (pc.why || {})[m.name] || m.name).join("; "))}">${bad.map((m) => m.name).join(", ")} cannot run on it</span>` : ""}<div class="spacer"></div>
      <button class="btn sm ghost" data-tog="${p.uid}">${p.open ? "hide fields" : "change size / seed"}</button><button class="btn sm ghost" data-rm="${p.uid}" title="remove">✕</button></div>
      <div class="b ${p.open ? "" : "hidden"}"><div class="params two">${fields}</div></div></div>`;
  }).join("");
  $$("#p-selected [data-rm]").forEach((b) => b.onclick = () => { S.problems = S.problems.filter((p) => p.uid != b.dataset.rm); delete S.compat[b.dataset.rm]; renderProblems(); renderPresets(); renderMethodList(); changed(); });
  $$("#p-selected [data-tog]").forEach((b) => b.onclick = () => { const p = S.problems.find((x) => x.uid == b.dataset.tog); p.open = !p.open; renderProblems(); });
  $$("#p-selected input[data-u]").forEach((inp) => inp.onchange = () => {
    const p = S.problems.find((x) => x.uid == inp.dataset.u);
    const v = parseVal(inp.value);
    if (v === undefined || showVal(v) === inp.dataset.def) delete p.edits[inp.dataset.k]; else p.edits[inp.dataset.k] = v;
    inp.classList.toggle("changed", inp.dataset.k in p.edits);
    changed(); fetchCompatD(p);
  });
  updateNext(); renderSummary();
}

/* ---------------------------------------------------------------- step 3: resources */
function renderMachineHint() {
  const r = S.sys.latest;
  if (!r) { setTimeout(renderMachineHint, 800); return; }
  const cores = r.cpu_per_core.length, g = (r.gpus || [])[0];
  $("#c-jobs").max = cores;
  if (!S.jobsTouched) { $("#c-jobs").value = Math.min(16, cores); $("#c-jobs-v").textContent = $("#c-jobs").value; }
  $("#r-machine").textContent = `${cores} cores · ${r.mem_total_gb.toFixed(0)} GB RAM${g ? " · " + g.name.replace("NVIDIA GeForce ", "") : " · no GPU"}`;
  $("#c-jobs-hint").textContent = `One run uses one core; default ${Math.min(16, cores)} of ${cores}. Runs on the GPU follow the switch below.`;
  if (!g) { const b = $$("#c-device button").find((x) => x.dataset.v === "gpu"); if (b) { b.disabled = true; b.title = "no NVIDIA GPU visible"; } }
}
/* dim(DLA) logging on / off (the checkbox in Plots & scope › Advanced; the estimate card sets the same box) */
function setDla(on) {
  const c = $("#c-dla");
  if (c.checked === on) return;
  c.checked = on;
  c.dispatchEvent(new Event("change")); c.dispatchEvent(new Event("input"));
  toast(on ? "dim(DLA) is logged at every step (exact closure, capped per step)" : "dim(DLA) logging is off: the runs are faster, the dim g chart stays empty");
}
/* Wall time of the experiment: the CPU slots are shared by all runs, the GPU by the runs that use it, and no
   experiment is shorter than its longest run. */
function wallTime(v, jobs, key) {
  const t = v.runs.map((r) => r[key] || 0), sum = (a) => a.reduce((x, y) => x + y, 0);
  const gpu = sum(v.runs.map((r) => (r.uses_gpu ? r[key] || 0 : 0))) / (v.gpu_parallel || 1);
  return Math.max(sum(t) / Math.max(1, Math.min(jobs, t.length)), jobs > 1 ? gpu : 0, t.reduce((a, b) => Math.max(a, b), 0));
}
function howParallel(v, jobs) {
  const n = v.runs.length, g = v.runs.filter((r) => r.uses_gpu).length, par = Math.min(jobs, n), gp = Math.min(v.gpu_parallel || 1, g, par);
  if (par <= 1) return n > 1 ? "one after another" : "for this run";
  if (g === n) return gp > 1 ? `with ${gp} at a time on the GPU` : "one after another on the GPU";
  return `with up to ${par} in parallel${g > 1 ? `, GPU runs ${gp > 1 ? gp + " at a time" : "one after another"}` : ""}`;
}
const estimate = debounce(async () => {
  if (S.w.step < 2 || !S.methods.length || !S.problems.length) return;
  let v;
  try { v = await api.post("/api/validate", payload()); } catch (e) { $("#r-est").innerHTML = `<div class="alert bad">${esc(e.message)}</div>`; return; }
  S.w.est = v; renderSummary();
  if (!v.ok) { $("#r-est").innerHTML = `<div class="alert bad">${v.errors.map(esc).join("<br>")}</div>`; return; }
  const recs = v.runs.map((r) => r.device_rec).filter(Boolean), nGpu = recs.filter((x) => x === "gpu").length;
  const jobs = +$("#c-jobs").value || 1, how = howParallel(v, jobs);
  const dlaOn = $("#c-dla").checked;
  const recTxt = !recs.length ? "" : nGpu === recs.length ? "GPU" : nGpu === 0 ? "CPU" : `auto (${nGpu} of ${recs.length} runs on the GPU)`;
  const tip = "Worst case = every run goes to its step limit (p_max / layers) without the stop rule firing; a run that converges or reaches its target stops earlier. Laptop basis (measured wall study), treat as ±2x.";
  const rows = v.runs.slice(0, 40).map((r) => `<tr><td class="mono" data-tip="${esc(r.run_id)}">${esc(r.method)}</td><td>${esc(r.problem)}</td>
      <td class="r" data-tip="${r.qubits_hw ? `on a quantum computer: ${r.qubits_hw} qubits ((n−1)² one-hot + 1 ancilla). Simulated exactly with ${r.dim} tour amplitudes: every other amplitude of that circuit stays exactly 0. ` : ""}${r.qubits ? r.qubits + " qubits, " : ""}state of ${r.dim ?? "?"} amplitudes${r.mem_gb ? `, about ${fmt(r.mem_gb)} GB` : ""}${r.fits === false ? " — does NOT fit the laptop" : ""}">${r.qubits_hw ? `${r.qubits_hw} <span class="faint">(tours ${r.dim})</span>` : r.qubits ?? (r.dim ? "d " + r.dim : "–")}</td>
      <td><span class="badge ${r.device_rec === "gpu" ? "acc" : ""}" data-tip="${esc(r.device_why || "")}">${(r.device_rec || "–").toUpperCase()}</span></td>
      <td class="r" data-tip="worst case without logging dim(DLA): ${r.rounds ?? "?"} steps">${r.t_nodla ? (r.est_label || "≈") + " " + fmtT(r.t_nodla) : "?"}</td>
      <td class="r" data-tip="${esc(r.dla_note || "worst case with the exact Lie-algebra logging on")}">${r.t_dla ? (r.est_label || "≈") + " " + fmtT(r.t_dla) : "?"}</td></tr>`).join("");
  $("#r-est").innerHTML = `<div class="big-num">${v.runs.length}<span> run${v.runs.length === 1 ? "" : "s"}</span></div>
    <div class="row" style="gap:10px;margin-top:6px"><label class="switch" data-tip="Log the exact dimension of the Lie algebra (dim g) after every step. It costs classical time only (no measurements), capped per step; off = faster runs and an empty dim g chart."><input type="checkbox" id="r-dla" ${dlaOn ? "checked" : ""}><i></i>log dim(DLA) at every step</label><span class="hint">or click one of the two estimates</span></div>
    <div class="est-pair">
      <button class="est-opt ${dlaOn ? "" : "on"}" data-dla="0" data-tip="${esc(tip)}"><div class="lbl-sm"><span class="radio"></span>dim(DLA) off · worst case</div><b>${fmtT(wallTime(v, jobs, "t_nodla"))}</b><span class="faint"> ${how}</span></button>
      <button class="est-opt ${dlaOn ? "on" : ""}" data-dla="1" data-tip="${esc(tip + ($("#c-dla-gpu").checked ? " The exact Lie-algebra closure runs on the GPU (R8) and is capped per step by the time cap." : " The exact Lie-algebra closure runs on the CPU and is capped per step by the time cap."))}"><div class="lbl-sm"><span class="radio"></span>dim(DLA) on · worst case</div><b>${fmtT(wallTime(v, jobs, "t_dla"))}</b><span class="faint"> ${how}</span></button>
    </div>
    <div class="est-rec" data-tip="${S.jobsTouched ? "you set this in Advanced settings" : "default: 16 runs at a time, one core each"}">Runs in parallel: <b>${jobs}</b>${S.jobsTouched ? ` <span class="badge warn">set by you</span>` : " (default)"}${v.runs.some((r) => r.uses_gpu) ? ` · GPU runs <b>${v.gpu_parallel > 1 ? `${v.gpu_parallel} at a time` : "one after another"}</b>` : ""} · optimizer <b>${esc($("#c-opt").value || "bfgs")}</b> · ${$("#c-budget").value || $("#c-wall").value ? `limits: ${esc([$("#c-budget").value && "B " + $("#c-budget").value, $("#c-wall").value && "≤ " + $("#c-wall").value + " s"].filter(Boolean).join(", "))}` : "no limits"} · dim g ${dlaOn ? "on" : "off"}</div>
    ${recTxt ? `<div class="est-rec" data-tip="Device auto already follows this: GPU from 15 qubits (2^15 amplitudes) up, CPU below, where GPU kernel-launch overhead makes it slower. The Lie-algebra logging always runs on the CPU.">Recommended device: <b>${recTxt}</b>${S.device !== "auto" && recs.length && ((S.device === "gpu") !== (nGpu === recs.length)) ? ` <span class="badge warn">you chose ${S.device.toUpperCase()}</span>` : ""}</div>` : ""}
    <table class="tbl est-tbl"><tr><th>method</th><th>problem</th><th class="r">qubits</th><th>device</th><th class="r">no DLA</th><th class="r">with DLA</th></tr>${rows}</table>
    ${v.runs.length > 40 ? `<div class="hint">first 40 of ${v.runs.length} runs shown</div>` : ""}
    <div class="hint">Worst case: every run goes to its step limit; hitting the stop rule or the target ends it earlier.</div>
    ${v.skipped.length ? `<div class="hint" style="margin-top:6px">${v.skipped.length} method × problem pair(s) skipped: the method cannot run on that problem.</div>` : ""}`;
  $("#r-dla").onchange = (e) => setDla(e.target.checked);
  $$("#r-est .est-opt").forEach((b) => b.onclick = () => setDla(b.dataset.dla === "1"));
}, 300);

/* ---------------------------------------------------------------- step 4: plots and scope */
function renderChartPick() {
  $("#s-charts").innerHTML = CHARTS.map((c) => `<button class="tile sm ${S.scope.charts.has(c.id) ? "sel" : ""}" data-c="${c.id}"><span class="tt"><span class="nm sans">${esc(c.title)}</span><span class="tick">✓</span></span><span class="ds">${esc(c.sub)}${CHART_NEEDS[c.id] ? ` · needs ${c.id === "dla" ? "the exact Lie algebra" : "the metric rank"}` : ""}</span></button>`).join("");
  $$("#s-charts .tile").forEach((t) => t.onclick = () => {
    const id = t.dataset.c;
    if (S.scope.charts.has(id)) S.scope.charts.delete(id); else { S.scope.charts.add(id); if (CHART_NEEDS[id]) $("#" + CHART_NEEDS[id]).checked = true; }
    renderChartPick(); saveScope(); changed();
  });
}
function saveScope() { localStorage.setItem("hpcqc-scope", JSON.stringify({ charts: [...S.scope.charts], metric: S.scope.metric })); applyScopeToLive(); }

/* ---------------------------------------------------------------- summary */
function renderSummary() {
  if (!S.cat || !S.w) return;
  const chip = (t, cls = "") => `<span class="chip static ${cls}">${esc(t)}</span>`;
  const chips = (names) => names.slice(0, 3).map((t) => chip(t)).join("") + (names.length > 3 ? `<span class="faint" title="${esc(names.join(", "))}">+${names.length - 3} more</span>` : "");
  const est = S.w.est, jobs = +$("#c-jobs").value || 1;
  const rows = [
    ["Method", S.methods.length ? chips(S.methods.map((m) => m.name + (Object.keys(m.edits).length ? " *" : ""))) : `<span class="faint">not chosen</span>`, 0],
    ["Problem", S.problems.length ? chips(S.problems.map((p) => (p.spec.preset || p.spec.type) + (Object.keys(p.edits).length ? " *" : ""))) : `<span class="faint">not chosen</span>`, 1],
    ["Resources", `${S.device === "auto" ? "auto device" : S.device.toUpperCase()} · ${jobs} parallel${$("#c-budget").value ? " · B " + esc($("#c-budget").value) : ""}${$("#c-wall").value ? " · ≤ " + esc($("#c-wall").value) + " s" : ""} · ${esc($("#c-opt").value)}`, 2],
    ["Scope", `${S.scope.charts.size} chart${S.scope.charts.size === 1 ? "" : "s"} · ${[$("#c-dla").checked ? "DLA" : null, $("#c-rank").checked ? "metric rank" : null].filter(Boolean).join(", ") || "no diagnostics"}`, 3],
  ];
  $("#w-sum").innerHTML = rows.map(([k, v, s]) => `<div class="sum-row" data-s="${s}"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("") +
    `<div class="sum-est">${est && est.ok ? `<div class="big-num">${est.runs.length}<span> run${est.runs.length === 1 ? "" : "s"}</span></div><div class="muted">≈ ${fmtT(wallTime(est, jobs, "est_s"))} wall time</div>` : est && !est.ok ? `<div class="alert bad" title="${esc(est.errors[0] || "")}">${esc(est.errors[0] || "")}</div>` : `<div class="hint">run count and time appear once a method and a problem are chosen</div>`}</div>`;
  $$("#w-sum .sum-row").forEach((r) => r.onclick = () => goStep(+r.dataset.s));
  $("#ws-0").textContent = S.methods.map((m) => m.name).join(", ");
  $("#ws-1").textContent = S.problems.map((p) => p.spec.preset || p.spec.type).join(", ");
  $("#ws-2").textContent = S.methods.length && S.problems.length ? `${S.device}, ${jobs}×` : "";
  $("#ws-3").textContent = S.methods.length && S.problems.length ? `${S.scope.charts.size} charts` : "";
  $("#ws-4").textContent = est && est.ok ? `${est.runs.length} runs` : "";
}

/* ---------------------------------------------------------------- config, validation, run */
function buildCfg() {
  const num = (id) => { const v = parseVal($(id).value); return typeof v === "number" ? v : null; };
  const cfg = { name: $("#c-name").value.trim() || "lab" };
  const sp = $("#c-seeds").value;
  cfg.seeds_policy = sp === "null" ? null : sp;
  cfg.problems = S.problems.map(problemSpec);
  const gseeds = parseSeeds($("#c-mseeds").value);
  cfg.methods = S.methods.map((m) => {
    const e = { name: m.name };
    if (Object.keys(m.edits).length) e.params = Object.assign({}, m.edits);
    const seeds = parseSeeds(m.seeds) || gseeds;
    if (seeds) e.seeds = seeds;
    if (m.label) e.label = m.label;
    return e;
  });
  cfg.optimizers = [Object.assign({ name: $("#c-opt").value }, parseKV($("#c-opt-args").value))];
  cfg.backend = { engine: "numpy", device: S.device, sequential: $("#c-seq").checked };
  cfg.budget = { B: num("#c-budget"), max_wall_s: num("#c-wall") };
  cfg.diagnostics = {
    dla: { enabled: $("#c-dla").checked, worker: $("#c-dla-worker").checked, time_cap_s: num("#c-dla-cap") ?? 30, ...($("#c-dla-gpu").checked ? { backend: "gpu" } : {}) },
    metric_rank: $("#c-rank").checked,
    monitor: { enabled: $("#c-monitor").checked, interval_s: 0.5 },
  };
  cfg.output = { plots: $("#c-plots").checked };
  return cfg;
}
function payload() {
  const base = { jobs: +$("#c-jobs").value || 1, force: $("#c-force").checked, resume: $("#c-resume").checked };
  return S.yamlMode ? Object.assign(base, { yaml: $("#y-text").value }) : Object.assign(base, { cfg: buildCfg() });
}
const changed = debounce(async () => {
  renderSummary();
  if (S.w && S.w.step >= 2) estimate();
  $("#c-out-hint").textContent = `results go to results/${$("#c-name").value.trim() || "lab"}/`;
  if (S.yamlMode) return;
  try { const r = await api.post("/api/yaml", { cfg: buildCfg() }); $("#y-preview").textContent = r.yaml; }
  catch (e) { $("#y-preview").textContent = `# not up to date: the GUI server did not answer (${e.message}). Is it still running?`; }
  if (S.w && S.w.step === 4) validate();
}, 250);
function toggleYaml() {
  S.yamlMode = !S.yamlMode;
  if (S.yamlMode) $("#y-text").value = $("#y-preview").textContent;
  $("#y-text").classList.toggle("hidden", !S.yamlMode);
  $("#y-preview").classList.toggle("hidden", S.yamlMode);
  $("#y-edit").textContent = S.yamlMode ? "back to my choices" : "edit by hand";
  $("#y-mode").textContent = S.yamlMode ? "edited by hand: Run uses this text" : "generated from your choices";
  if (!S.yamlMode) changed();
}
async function loadConfigFile() {
  const p = $("#y-load").value;
  if (!p) return;
  let r;
  try { r = await api.get(`/api/config?path=${encodeURIComponent(p)}`); } catch (e) { return toast("could not load the config: " + e.message, true); }
  if (!S.yamlMode) toggleYaml();
  $("#y-text").value = r.yaml;
  $("#y-mode").textContent = `loaded ${p}: Run uses this text`;
  $("#y-box").open = true;
  validate();
}
async function validate() {
  $("#v-out").innerHTML = `<div class="empty">checking…</div>`;
  try { const v = await api.post("/api/validate", payload()); S.w.est = v; renderSummary(); renderValidation(v); }
  catch (e) { $("#v-out").innerHTML = `<div class="alert bad">${esc(e.message)}</div>`; }
}
function renderValidation(v) {
  if (!v.ok) { $("#v-out").innerHTML = `<div class="alert bad"><b>${v.errors.length} problem${v.errors.length > 1 ? "s" : ""}</b><ul>${v.errors.map((e) => `<li>${esc(e)}</li>`).join("")}</ul></div>`; return; }
  const jobs = +$("#c-jobs").value || 1;
  $("#v-out").innerHTML = `<div class="alert good"><b>${v.runs.length} run${v.runs.length === 1 ? "" : "s"}</b> · ≈ ${fmtT(v.est_total_s)} of compute, ≈ ${fmtT(wallTime(v, jobs, "est_s"))} ${howParallel(v, jobs)} · results in <code>${esc(v.out_dir)}</code>${v.skipped.length ? ` · ${v.skipped.length} pair(s) skipped` : ""}</div>
    <div class="tbl-wrap" style="max-height:360px;margin-top:10px"><table class="tbl"><tr><th>method</th><th>problem</th><th>settings</th><th class="r">estimate</th></tr>
    ${v.runs.map((r) => `<tr><td class="mono">${esc(r.method)}</td><td>${esc(r.problem)}</td><td class="mono faint">${esc(Object.entries(r.params).map(([k, x]) => `${k}=${showVal(x)}`).join(" "))}</td><td class="r">${fmtT(r.est_s)}</td></tr>`).join("")}</table></div>
    ${v.skipped.length ? `<details style="margin-top:6px"><summary class="hint">skipped pairs</summary><pre class="code">${esc(v.skipped.join("\n"))}</pre></details>` : ""}`;
}
async function run() {
  const btn = $("#btn-run"); btn.disabled = true;
  try {
    const r = await api.post("/api/run", payload());
    if (!r.ok) { renderValidation({ ok: false, errors: r.errors }); return; }
    toast(`started: ${r.job.config}`);
    S.live.metric = S.scope.metric;
    await refreshDirs();
    openLive(r.job.dir, true);  // force: a rerun into the same folder must drop the old runs and offsets
    toast(`watching ${r.job.dir} — the runs appear here as they start`);
  } catch (e) { toast(e.message, true); }
  finally { btn.disabled = false; }
}

/* ================================================================== LIVE */
const CHARTS = [
  { id: "q_step", title: "Quality per step", sub: "click a line to select its run", x: "step" },
  { id: "q_budget", title: "Quality against measurement cost", sub: "cost in budget units (an energy estimate = 1, a gradient component = 2), log axis", x: "budget", logX: true },
  { id: "E", title: "Energy ⟨H⟩", sub: "dashed: exact ground energy E₀", x: "step" },
  { id: "dla", title: "dim of the Lie algebra", sub: "▲ = lower bound (closure capped / timed out)", x: "step" },
  { id: "rank", title: "Metric rank vs parameters", sub: "solid: rank · dashed: parameters", x: "step" },
  { id: "q_cnots", title: "Quality against circuit CNOTs", sub: "CNOTs of the circuit on hardware (all-to-all, no routing)", x: "CNOTs" },
  { id: "cnots", title: "Circuit cost", sub: "CNOTs on hardware per step (all-to-all, no routing)", x: "step" },
];
function applyScopeToLive() {
  const sc = S.scope || { charts: new Set(CHARTS.map((c) => c.id)) };
  $$("#l-charts .chart-card").forEach((c) => c.classList.toggle("hidden", !sc.charts.has(c.dataset.c)));
  const pick = $("#l-chartpick");
  if (!pick) return;
  pick.innerHTML = CHARTS.map((c) => `<span class="chip ${sc.charts.has(c.id) ? "on" : ""}" data-c="${c.id}" title="${esc(c.sub)}">${esc(c.title.replace(/ ⟨H⟩/, "").replace(" of the Lie algebra", " g"))}</span>`).join("");
  $$("#l-chartpick .chip").forEach((ch) => ch.onclick = () => {
    if (!S.scope) return;
    S.scope.charts.has(ch.dataset.c) ? S.scope.charts.delete(ch.dataset.c) : S.scope.charts.add(ch.dataset.c);
    saveScope(); if (typeof renderChartPick === "function" && S.cat) renderChartPick();
    S.live.dirty = true; renderLive();
  });
}
function initLive() {
  const host = $("#l-charts");
  host.innerHTML = `<div class="legend" id="l-legend" style="grid-column:1/-1"></div>` + CHARTS.map((c) => `<div class="card chart-card" data-c="${c.id}"><div class="hd"><h2>${c.title}</h2><span class="sub">${c.sub}</span></div><div class="bd"><div class="chart" id="ch-${c.id}"></div></div></div>`).join("");
  S.charts = {};
  for (const c of CHARTS) {
    S.charts[c.id] = new LineChart($("#ch-" + c.id), {
      xLabel: c.x, logX: !!c.logX, xInt: c.x === "step",
      onClick: (x, s) => { if (s && s.run) { S.live.focus = s.run; S.live.focusPinned = true; if (c.x === "step") { S.live.step = x; $("#i-follow").checked = false; } S.live.dirty = true; renderLive(); } },
    });
  }
  applyScopeToLive();
  S.mc = new LineChart($("#mc-chart"), { xLabel: "s ago", yFmt: (v) => fmt(v) + "%", xFmt: (v) => fmt(-v) });
  $("#l-dir").onchange = () => openLive($("#l-dir").value);
  $("#l-compare").onclick = comparePicker;
  $("#l-prob").onchange = () => { S.live.prob = $("#l-prob").value; S.live.dirty = true; renderLive(); };
  $("#l-metric").onchange = () => { S.live.metric = $("#l-metric").value; S.live.dirty = true; renderLive(); };
  $$("#l-colorby button").forEach((b) => b.onclick = () => { S.live.colorBy = b.dataset.v; $$("#l-colorby button").forEach((x) => x.classList.toggle("on", x === b)); S.live.dirty = true; renderLive(); });
  $("#i-follow").onchange = () => { if ($("#i-follow").checked) S.live.step = null; renderLive(); };
}
/* fresh: wait for a new scan of results/; otherwise the server answers at once from its last scan */
async function refreshDirs(fresh) {
  let dirs;
  try { dirs = await api.get("/api/experiments" + (fresh === true ? "" : "?cached=1")); } catch (e) { return; }  // server away: keep the list
  const cur = S.live.dir;
  if (cur && !dirs.some((d) => d.dir === cur)) dirs.unshift({ dir: cur, runs: 0, live: 0, running: true });  // just started: no files yet
  S.results.dirs = dirs;
  const key = cur + JSON.stringify(dirs);
  if (key === S.results.dirsKey) return;  // nothing new: leave the lists (scroll position, keyboard focus) alone
  S.results.dirsKey = key;
  $("#l-dir").innerHTML = `<option value="">choose a result folder…</option>` + S.results.dirs.map((d) => `<option value="${esc(d.dir)}" ${d.dir === cur ? "selected" : ""}>${d.running ? "● " : ""}${esc(d.dir)}  (${Math.max(d.runs, d.live)} run${Math.max(d.runs, d.live) === 1 ? "" : "s"})</option>`).join("");
  renderDirList();
}
function openLive(dir, force) {
  if (dir !== S.live.dir || force) Object.assign(S.live, { gen: (S.live.gen || 0) + 1, more: 0, jobs: [], lastPoll: 0, dir, offsets: {}, sigs: {}, sigX: {}, focusPinned: false, runs: {}, order: [], focus: null, hidden: new Set(), step: null, prob: S.live.extra.length ? "__all" : "", dirty: true, extra: S.live.extra.filter((d) => d !== dir), offX: {}, jobsX: {} });
  renderExtra();
  $("#l-dir").value = dir || "";
  if (dir && $("#l-dir").value !== dir) { const o = document.createElement("option"); o.value = dir; o.textContent = `● ${dir}  (starting…)`; $("#l-dir").prepend(o); $("#l-dir").value = dir; }
  switchView("live");
  pollLive();
}
const newRun = (id, rid, dir, source) => ({ id, rid, dir, header: null, steps: [], narr: {}, views: {}, view0: null, phase: null, intro: [], final: null, error: null, source, tLast: 0 });
/* Merge one /api/live reply into the runs. Runs of compared folders are keyed "<folder>::<run id>". */
function mergeLive(r, dir, offsets, sigs, main) {
  const L = S.live;
  for (const [rid, upd] of Object.entries(r.runs)) {
    offsets[rid] = upd.offset;
    if (upd.sig !== undefined) sigs[rid] = upd.sig;
    const key = main ? rid : dir + "::" + rid;
    if (upd.reset) { delete L.runs[key]; L.dirty = true; }  // the run was started again
    let run = L.runs[key];
    if (!run) { run = L.runs[key] = newRun(key, rid, dir, upd.source); if (!L.order.includes(key)) L.order.push(key); }
    if (upd.slim) run.slim = true;
    for (const ev of upd.events) applyEvent(run, ev);
    if (upd.events.length) L.dirty = true;
  }
}
/* Finished runs arrive "slim": the chart numbers only (gui/overview.py). The selected run gets everything. */
async function loadFull(run) {
  if (!run || !run.slim || run.loading) return;
  run.loading = true;
  let r;
  try { r = await api.post("/api/live_run", { dir: run.dir, run: run.rid }); }
  catch (e) { run.slim = false; run.loading = false; toast("could not load the details of this run: " + e.message, true); return; }
  if (S.live.runs[run.id] !== run) return;  // reset or closed meanwhile
  const full = newRun(run.id, run.rid, run.dir, run.source);
  for (const ev of r.events) applyEvent(full, ev);
  Object.assign(run, full, { slim: false, loading: false, status: run.status, job: run.job });
  S.live.dirty = true; renderLive();
}
async function pollLive() {
  const L = S.live;
  if (!L.dir) { renderLive(); renderNow(); return; }
  if (L.busy) return;
  const dir = L.dir, gen = L.gen;
  let r;
  L.busy = true;
  try { r = await api.post("/api/live", { dir, offsets: L.offsets, sigs: L.sigs, slim: true }); } catch (e) { L.pollFail = (L.pollFail || 0) + 1; renderNow(); return; } finally { L.busy = false; }
  if (L.dir !== dir || L.gen !== gen) { if (L.dir) setTimeout(pollLive, 0); return; }  // the folder changed while the request was out
  L.pollFail = 0; L.lastPoll = Date.now() / 1000; L.serverAtPoll = typeof r.now === "number" ? r.now : L.lastPoll;
  L.jobs = r.jobs || [];
  if (typeof r.now === "number") L.skew = r.now - Date.now() / 1000;  // server clock minus page clock
  mergeLive(r, dir, L.offsets, L.sigs, true);
  let more = r.more || 0;
  const xbusy = L.busyX; L.busyX = true;  // one request per compared folder at a time (offsets advance on reply)
  for (const xd of xbusy ? [] : L.extra.slice()) {  // compared experiments: same events, run ids prefixed with their folder
    let rx;
    try { rx = await api.post("/api/live", { dir: xd, offsets: L.offX[xd] || {}, sigs: L.sigX[xd] || {}, slim: true }); } catch (e) { continue; }
    if (!L.extra.includes(xd) || L.dir !== dir || L.gen !== gen) continue;
    L.jobsX[xd] = rx.jobs || [];
    mergeLive(rx, xd, L.offX[xd] = L.offX[xd] || {}, L.sigX[xd] = L.sigX[xd] || {}, false);
    more += rx.more || 0;
  }
  if (!xbusy) L.busyX = false;
  L.more = more;
  if (more) setTimeout(() => pollLive().catch(() => {}), 0);  // a large folder comes in pieces: fetch the next one now
  for (const run of Object.values(L.runs)) {
    const jobs = run.dir && run.dir !== dir ? (L.jobsX[run.dir] || []) : L.jobs;
    run.job = jobOfRun(run, jobs);
    const jr = !!run.job && run.job.state === "running";
    // a run whose launch is known is running exactly while that launch runs; without a known launch (CLI runs)
    // recent writes are the only sign
    const recent = Date.now() / 1000 + (L.skew || 0) - run.tLast < 30;
    const st = run.error ? "error" : run.final ? (run.final.reached ? "reached" : "done") : jr || (!run.job && recent) ? "running" : "stopped";
    if (st !== run.status) { run.status = st; L.dirty = true; }
  }
  const runningId = L.order.find((id) => L.runs[id].status === "running");
  // follow the running run unless the user picked one; never stay on a finished run of an earlier launch
  const opt = $("#l-dir").selectedOptions[0];  // the folder was listed as "(starting…)": refresh its label now
  if (opt && /starting/.test(opt.textContent) && L.order.length && !L.dirsBusy) { L.dirsBusy = true; refreshDirs(true).finally(() => { L.dirsBusy = false; }); }
  if (!L.focus || !L.runs[L.focus] || (!L.focusPinned && runningId && L.runs[L.focus].status !== "running")) L.focus = runningId || L.order[0] || null;
  renderLive();
  renderNow();
}
/* Once a second while something is written in the watched folders, every 5 s otherwise (a run started from a terminal
   still shows up by itself). */
function liveTick() {
  const L = S.live;
  if (!$("#view-live").classList.contains("active") || document.hidden) return;
  const busy = !L.dir || L.pollFail || L.order.some((id) => L.runs[id] && L.runs[id].status === "running")
    || [L.jobs, ...Object.values(L.jobsX)].some((js) => (js || []).some((j) => j.state === "running"));
  if (busy || Date.now() / 1000 - (L.lastPoll || 0) >= 5) return pollLive();
}
/* the job (launch) a run belongs to: the latest job of its folder that started before the run did. A run that
   started before the running job is a leftover of an earlier launch, not part of the running one. */
function jobOfRun(run, jobs) {
  if (!jobs || !jobs.length) return null;
  if (!run.t0) return jobs[jobs.length - 1];  // no start event (json only): assume the latest
  const own = jobs.filter((j) => (j.started || 0) <= run.t0 + 2).sort((a, b) => a.started - b.started);
  return own.length ? own[own.length - 1] : null;
}
function applyEvent(run, ev) {
  run.tLast = typeof ev.t === "number" ? ev.t : run.tLast;
  if (ev.type === "phase" && ev.fallback) run.fallback = ev.fallback;
  if (ev.type === "start") { run.t0 = ev.t; run.header = ev.header; run.intro = ev.intro || []; run.replayed = !!ev.replayed; run.view0 = ev.view || null; }
  else if (ev.type === "step") { run.steps.push(ev.rec); run.narr[ev.rec.step] = ev.narration || []; if (ev.view) run.views[ev.rec.step] = ev.view; }
  else if (ev.type === "phase") { run.phase = ev; }
  else if (ev.type === "end") {
    run.final = ev.final; run.stopText = ev.stop_text;
    if (ev.dla) ev.dla.forEach((d, i) => { if (d && run.steps[i]) run.steps[i].dla = d; });
  } else if (ev.type === "error") { run.error = ev.traceback; }
}
function runLabel(run) {
  const h = run.header || {};
  const m = (h.method && h.method.name) || "?";
  const p = (h.problem && h.problem.name) || "";
  const pool = h.method && h.method.params && h.method.params.pool;
  const rid = run.rid || run.id;
  const seed = (rid.match(/-s(\d+)$/) || [])[1];
  return { m, p, pool, seed, group: rid.replace(/-s\d+$/, "").replace(/^[^-]+-/, ""), exp: expName(run.dir) };
}
const expName = (d) => String(d || "").replace(/^results\//, "");
/* the method part of a run id "<experiment>-<problem>-<method[settings]>-<optimizer>-s<seed>" (no problem, no seed) */
function methodKey(r) { const g = runLabel(r).group, parts = g.split("-"); return parts.length >= 3 ? parts.slice(1).join("-") : g; }
const methodText = (k) => k.replace(/-bfgs$/, "").replace(/[[\]]/g, " ").replace(/_/g, " ").replace(/\s+/g, " ").trim();
function colorKey(r, id) { return S.live.colorBy === "run" ? id : S.live.colorBy === "exp" ? (r && r.dir) || S.live.dir : methodKey(r); }
function renderExtra() {
  const L = S.live;
  $("#l-extra").innerHTML = L.extra.map((d) => `<span class="chip on" data-tip="compared experiment ${esc(d)}: click × to remove">${esc(expName(d))} <b class="x" data-x="${esc(d)}">×</b></span>`).join("");
  $$("#l-extra [data-x]").forEach((b) => b.onclick = () => setExtra(L.extra.filter((x) => x !== b.dataset.x)));
}
function setExtra(dirs) {
  const L = S.live;
  const drop = L.extra.filter((d) => !dirs.includes(d));
  for (const d of drop) { for (const id of Object.keys(L.runs)) if (L.runs[id].dir === d) delete L.runs[id]; delete L.offX[d]; delete L.jobsX[d]; }
  L.order = L.order.filter((id) => L.runs[id]);
  if (L.focus && !L.runs[L.focus]) L.focus = null;
  L.extra = dirs.filter((d) => d && d !== L.dir);
  if (L.extra.length) { L.colorBy = "exp"; if (!L.prob) L.prob = "__all"; }
  else if (L.colorBy === "exp") L.colorBy = "group";
  $$("#l-colorby button").forEach((x) => x.classList.toggle("on", x.dataset.v === L.colorBy));
  renderExtra(); L.dirty = true; L.lastPoll = 0; pollLive();
}
async function comparePicker() {
  const L = S.live;
  if (!L.dir) { toast("open an experiment first, then compare it with others"); return; }
  const draw = () => {
    const ticked = new Set($$(".cmp-list input:checked").map((i) => i.value));
    const dirs = S.results.dirs.filter((d) => d.dir !== L.dir);
    openDrawer("Compare with other experiments", `<p class="hint">The runs of the experiments you tick are drawn on the same charts as <b>${esc(expName(L.dir))}</b>, one colour per experiment. Different problems are shown together (“Problem: all problems”); pick one problem there to compare like with like. Use the Results tab for tables of medians.</p>
    <div class="cmp-list">${dirs.map((d) => `<label class="cmp-row"><input type="checkbox" value="${esc(d.dir)}" ${L.extra.includes(d.dir) ? "checked" : ""}> <span class="mono">${esc(expName(d.dir))}</span> <span class="faint">${Math.max(d.runs, d.live)} run${Math.max(d.runs, d.live) === 1 ? "" : "s"}${d.running ? " · ● running" : ""}</span></label>`).join("") || `<div class="empty">no other result folders</div>`}</div>
    <div class="row" style="margin-top:12px;gap:8px"><button class="btn primary" id="cmp-apply">Show on the charts</button><button class="btn ghost" id="cmp-clear">Clear comparison</button></div>`, "compare");
    $$(".cmp-list input").forEach((i) => { if (ticked.has(i.value)) i.checked = true; });
    $("#cmp-apply").onclick = () => { setExtra($$(".cmp-list input:checked").map((i) => i.value)); closeDrawer(); };
    $("#cmp-clear").onclick = () => { setExtra([]); closeDrawer(); };
  };
  draw();  // at once, from the list the page has; again when a new scan finds folders made since (a run just started)
  const before = JSON.stringify(S.results.dirs.map((d) => d.dir));
  await refreshDirs(true);
  if ($("#drawer").dataset.kind === "compare" && !$("#drawer").classList.contains("hidden") && JSON.stringify(S.results.dirs.map((d) => d.dir)) !== before) draw();
}
function colors() {
  const L = S.live, pal = PALETTE[theme()], keys = [], map = {};
  for (const id of L.order) {
    const k = colorKey(L.runs[id], id);
    if (!(k in map)) { map[k] = keys.length < pal.length ? pal[keys.length] : OTHER[theme()]; keys.push(k); }
  }
  const out = {};
  for (const id of L.order) out[id] = map[colorKey(L.runs[id], id)];
  return { out, map };
}
const QNAME = {
  r: "approximation ratio r (1 = optimum)",
  "|err|": "energy error |E − E₀|",
  E: "energy ⟨H⟩",
  p_opt: "P(optimal solution)",
  feas: "P(feasible)",
  leak: "leak out of the symmetry sector",
  cut: "expected cut value",
  p1: "P(tour within 1 % of optimum)",
  E_abs: "absolute energy (with offset)",
};
function qualityOf(run, rec) {
  const m = rec.metrics || {}, M = S.live.metric;
  if (M === "auto") {
    if ("r" in m) return { v: m.r, key: "r" };
    if ("err" in m) return { v: Math.abs(m.err), key: "|err|" };
    return { v: rec.E, key: "E" };
  }
  if (M === "E") return { v: rec.E, key: "E" };
  if (M === "err") return { v: m.err === undefined ? null : Math.abs(m.err), key: "|err|" };
  return { v: m[M] ?? null, key: M };
}
function renderLive() {
  const L = S.live;
  $("#live-dot").classList.toggle("hidden", !(S.jobsAll || []).some((j) => j.state === "running"));
  renderJobPill();
  const runs = L.order.map((id) => L.runs[id]);
  $("#l-runcount").textContent = L.more ? `loading ${runs.length} of ${runs.length + L.more}…` : runs.length ? `${runs.length} · ${runs.filter((r) => r.status === "running").length} running` : "";
  if (!L.dir) { $("#l-runs").innerHTML = `<div class="empty">Choose a result folder above, or start a run from Configure.</div>`; }
  if (!L.dirty) return;
  L.dirty = false;
  // metric options
  const keys = new Set(["auto", "E", "err"]);
  runs.forEach((r) => { const s = r.steps[r.steps.length - 1]; if (s) Object.keys(s.metrics || {}).forEach((k) => keys.add(k)); });
  const cur = L.metric;
  $("#l-metric").innerHTML = [...keys].map((k) => `<option value="${k}" ${k === cur ? "selected" : ""}>${k === "auto" ? "auto (r, else |error|)" : k === "err" ? QNAME["|err|"] : QNAME[k] || k}</option>`).join("");
  // problem filter: the charts share one axis, so they show one problem at a time unless "all problems" is chosen
  const probOf = (r) => (r.header && r.header.problem && r.header.problem.name) || "?";
  const probs = [...new Set(runs.map(probOf))];
  const focusProb = L.runs[L.focus] ? probOf(L.runs[L.focus]) : probs[0];
  const prob = L.prob === "__all" ? null : L.prob && probs.includes(L.prob) ? L.prob : probs.length > 1 ? focusProb : null;
  $("#l-prob").innerHTML = `<option value="">auto: ${esc(probs.length > 1 ? "the selected run's (" + (focusProb || "") + ")" : "all")}</option>` +
    probs.map((p) => `<option value="${esc(p)}" ${L.prob === p ? "selected" : ""}>${esc(p)}</option>`).join("") +
    `<option value="__all" ${L.prob === "__all" ? "selected" : ""}>all problems</option>`;
  const { out: col, map: cmap } = colors();
  // run list
  let lastDir = null;
  $("#l-runs").innerHTML = runs.map((r) => {
    const lb = runLabel(r), last = r.steps[r.steps.length - 1];
    const head = L.extra.length && r.dir !== lastDir ? `<div class="tile-sep exp-sep" data-tip="experiment ${esc(r.dir)}">${esc(expName(r.dir))}${r.dir === L.dir ? " (main)" : ""}</div>` : "";
    lastDir = r.dir;
    const q = last ? qualityOf(r, last) : null;
    const stTxt = { running: "running", done: "done", reached: "✓ target", error: "error", stopped: "stopped" }[r.status] || "";
    return head + `<div class="run-row ${L.focus === r.id ? "focus" : ""} ${L.hidden.has(r.id) || (prob && probOf(r) !== prob) ? "hidden-run" : ""}" data-r="${esc(r.id)}">
      <span class="sw" style="background:${col[r.id]}" data-h="${esc(r.id)}" title="show / hide in the charts"></span>
      <span class="t1" title="${esc(r.id)}">${esc(lb.m)}${lb.pool ? ` <span class="faint">${esc(lb.pool)}</span>` : ""}</span>
      <span class="st ${r.status}">${r.status === "running" ? `<span class="pulse" style="display:inline-block;margin-right:4px"></span>` : ""}${stTxt}</span>
      <span class="t2"><span>${esc(lb.p)}${lb.seed !== undefined ? ` · s${lb.seed}` : ""}</span><span>k=${last ? last.step : 0}</span>${q && q.v !== null ? `<span>${q.key} ${fmt(q.v)}</span>` : ""}</span></div>`;
  }).join("") || (L.dir ? `<div class="empty">no runs in this folder yet…</div>` : $("#l-runs").innerHTML);
  $$("#l-runs .run-row").forEach((e) => e.onclick = (ev) => {
    if (ev.target.dataset.h) { const id = ev.target.dataset.h; L.hidden.has(id) ? L.hidden.delete(id) : L.hidden.add(id); }
    else { L.focus = e.dataset.r; L.focusPinned = true; L.step = null; $("#i-follow").checked = true; }
    L.dirty = true; renderLive();
  });
  // legend (colour key)
  const visKeys = new Set(runs.filter((r) => !prob || probOf(r) === prob).map((r) => colorKey(r, r.id)));
  const rep = {};  // one run per colour: "method · pool"; the full settings only where two colours would read the same
  runs.forEach((r) => { const k = colorKey(r, r.id); if (!(k in rep)) rep[k] = r; });
  const short = (k) => { const lb = runLabel(rep[k]); return lb.m + (lb.pool ? " · " + lb.pool : ""); };
  const same = {};  // short label -> the colour keys that share it
  visKeys.forEach((k) => { (same[short(k)] = same[short(k)] || []).push(k); });
  const toks = (k) => ((k.match(/\[([^\]]*)\]/) || [])[1] || "").split("_").filter(Boolean).concat(k.endsWith("-bfgs") ? [] : [k.split("-").pop()]);
  const mlabel = (k) => {  // "qaoa_layerwise (seed1)": only the settings in which it differs from the others
    const ks = same[short(k)];
    if (ks.length < 2) return short(k);
    const common = toks(ks[0]).filter((t) => ks.every((x) => toks(x).includes(t)));
    const own = toks(k).filter((t) => !common.includes(t));
    return own.length ? `${short(k)} (${own.join(" ")})` : methodText(k);
  };
  const legend = Object.entries(cmap).filter(([k]) => visKeys.has(k)).slice(0, 12).map(([k, c]) => `<span title="${esc(k)}"><i style="background:${c}"></i>${esc(L.colorBy === "exp" ? expName(k) : L.colorBy === "run" ? k.replace(/^.*::/, "").replace(/^[^-]+-/, "") : mlabel(k))}</span>`).join("");
  $("#l-legend").innerHTML = runs.length > 1 ? legend : "";
  // charts
  const vis = runs.filter((r) => !L.hidden.has(r.id) && (!prob || probOf(r) === prob));
  const focus = L.focus;
  const sty = (r) => ({ width: r.id === focus ? 2.6 : 1.7, opacity: !focus || r.id === focus || vis.length < 2 ? 1 : 0.5 });
  const name = (r) => { const lb = runLabel(r); return `${L.extra.length ? lb.exp + ": " : ""}${lb.m}${lb.pool ? " " + lb.pool : ""} · ${lb.p}${lb.seed !== undefined ? " s" + lb.seed : ""}`; };
  const ser = (fn, extra = {}) => vis.map((r) => Object.assign({ id: r.id, run: r.id, name: name(r), color: col[r.id], pts: r.steps.map((s) => fn(s, r)) }, sty(r), extra));
  const qkeys = new Set();
  vis.forEach((r) => r.steps.forEach((s) => qkeys.add(qualityOf(r, s).key)));
  const logQ = [...qkeys].every((k) => k === "|err|" || k === "leak") && qkeys.size > 0;
  const mol = vis.some((r) => r.header && r.header.problem && r.header.problem.kind === "molecule");
  const qrefs = logQ && mol ? [{ y: 1.6e-3, label: "chemical accuracy" }] : [];
  const ylab = [...qkeys].join(", ");
  const qname = [...qkeys].map((k) => QNAME[k] || k).join(" · ") || "quality";
  ["q_step", "q_budget", "q_cnots"].forEach((id) => {
    const el = document.querySelector(`#l-charts .chart-card[data-c="${id}"] .hd h2`);
    if (el) el.textContent = CHARTS.find((c) => c.id === id).title.replace("Quality", qname.charAt(0).toUpperCase() + qname.slice(1));
  });
  S.charts.q_step.update(ser((s, r) => [s.step, qualityOf(r, s).v]), { logY: logQ, refs: qrefs, yLabel: ylab });
  S.charts.q_budget.update(ser((s, r) => [s.budget, qualityOf(r, s).v]), { logY: logQ, refs: qrefs });
  S.charts.q_cnots.update(ser((s, r) => [s.cnots ?? null, qualityOf(r, s).v]).map((x) => Object.assign(x, { pts: x.pts.filter((p) => p[0] !== null) })), { logY: logQ, refs: qrefs, empty: "no CNOT count logged" });
  const e0 = {};
  vis.forEach((r) => { const p = r.header && r.header.problem; if (p && p.E0 !== null && p.E0 !== undefined) e0[p.name] = p.E0; });
  S.charts.E.update(ser((s) => [s.step, s.E]), { refs: Object.entries(e0).map(([n, y]) => ({ y, label: Object.keys(e0).length > 1 ? `E₀ ${n}` : "E₀" })) });
  const dser = vis.map((r) => {
    const lower = new Set();
    const pts = r.steps.map((s, i) => {
      const d = s.dla || {};
      if (d.dim === null || d.dim === undefined) { if (d.lower_bound) { lower.add(i); return [s.step, d.lower_bound, { prefix: "≥ " }]; } return [s.step, null]; }
      return [s.step, d.dim];
    });
    return Object.assign({ id: r.id, run: r.id, name: name(r), color: col[r.id], pts, lower }, sty(r));
  });
  let dmax = 1, dmin = Infinity;
  for (const s of dser) for (const p of s.pts) if (p[1] > 0) { if (p[1] > dmax) dmax = p[1]; if (p[1] < dmin) dmin = p[1]; }
  dmin = Math.min(dmin, dmax);
  S.charts.dla.update(dser, { logY: dmax / Math.max(dmin, 1) > 200, empty: "no DLA logged (enable “exact DLA”)" });
  S.charts.rank.update([...ser((s) => [s.step, s.metric_rank]), ...ser((s) => [s.step, s.n_params], { dash: "5 4", width: 1.3, noHover: false })].map((s, i) => i >= vis.length ? Object.assign(s, { name: s.name + " (params)" }) : s), { empty: "no metric rank logged" });
  S.charts.cnots.update(ser((s) => [s.step, s.cnots]), { empty: "no CNOT count logged" });
  renderFocus();
}
function renderJobPill() {
  const L = S.live, j = (L.jobs || []).slice(-1)[0];
  if (!j) { $("#l-job").innerHTML = ""; return; }
  const cls = j.state === "running" ? "run" : j.state === "failed" ? "fail" : "";
  $("#l-job").innerHTML = `<span class="pill ${cls}">${j.state === "running" ? `<span class="pulse"></span>` : ""}${j.state} · ${fmtT(j.elapsed_s)}</span>
    ${j.state === "running" ? `<button class="btn sm danger" id="l-stop">Stop</button>` : `<button class="btn sm" id="l-rerun" data-tip="Start this experiment again from its saved config (${esc(j.config)}), into the same folder. Runs that already finished are kept and skipped (resume); unfinished runs start from the beginning.">Run again</button>`}<button class="btn sm ghost" id="l-log">log</button>`;
  if ($("#l-stop")) $("#l-stop").onclick = async () => { if (confirm("Stop this experiment (all its runs)?")) { try { await api.post("/api/stop", { id: j.id }); toast("stopping…"); pollLive().then(pollJobs).catch(() => {}); } catch (e) { toast("could not reach the GUI server to stop it: " + e.message, true); } } };
  if ($("#l-rerun")) $("#l-rerun").onclick = async () => {
    if (!confirm(`Run ${j.config} again into ${j.dir}? Finished runs are kept.`)) return;
    try {
      const c = await api.get(`/api/config?path=${encodeURIComponent(j.config)}`);
      const r = await api.post("/api/run", { yaml: c.yaml, jobs: 1, resume: true });
      if (!r.ok) { toast((r.errors || ["could not start"]).join("; "), true); return; }
      toast(`started again: ${r.job.config}`);
      pollJobs().catch(() => {});
      await refreshDirs();
      openLive(r.job.dir, true);
    } catch (e) { toast(e.message, true); }
  };
  $("#l-log").onclick = () => openDrawer(`log · ${j.config}`, `<pre>${esc((j.log_tail || []).join("\n"))}</pre>`);
}
function renderFocus() {
  const L = S.live, r = L.runs[L.focus];
  if (r && r.slim) loadFull(r);
  renderNow();
  if (!r) { $("#pv-body").innerHTML = `<div class="empty">Select a run.</div>`; $("#pv-sub").textContent = ""; }
  if (!r) { $("#l-kpis").innerHTML = ""; $("#i-body").innerHTML = `<div class="empty">Select a run.</div>`; $("#t-body").innerHTML = `<div class="empty">The method explains every step here.</div>`; $("#c-body").innerHTML = ""; return; }
  const n = r.steps.length;
  const follow = $("#i-follow").checked || L.step === null;
  const idx = follow ? n - 1 : Math.max(0, Math.min(n - 1, r.steps.findIndex((s) => s.step === L.step)));
  const s = r.steps[idx];
  const lb = runLabel(r);
  $("#i-title").textContent = `${lb.m} · ${lb.p}`;
  // problem picture for the selected step (state view from the live file)
  const sv = s ? r.views[s.step] : null;
  $("#pv-body").innerHTML = window.drawProblem(r.view0, sv);
  $("#pv-sub").textContent = s ? `${lb.p} · step ${s.step}${sv ? "" : r.view0 ? " (no snapshot for this step)" : ""}` : lb.p;
  // KPIs
  if (s) {
    const q = qualityOf(r, s), d = s.dla || {}, f = r.final;
    const kp = [
      ["step", s.step, `${s.n_layers ?? "–"} layers`],
      ["energy", fmt(s.E), r.header && r.header.problem && r.header.problem.E0 !== undefined ? `E₀ ${fmt(r.header.problem.E0)}` : ""],
      [q.key, fmt(q.v), s.reached ? "target reached" : "target not yet"],
      ["budget", fmt(s.budget), `+${fmt(s.budget_step)} (sel ${fmt(s.budget_sel)})`],
      ["params", s.n_params, s.cnots !== null && s.cnots !== undefined ? `${s.cnots} CNOTs` : ""],
      ["dim g", d.dim ?? (d.lower_bound ? "≥" + d.lower_bound : "–"), d.status ? `${d.status}${d.seconds !== undefined ? ` · ${fmt(d.seconds)} s` : ""}` : ""],
      ["rank", s.metric_rank ?? "–", s.metric_rank !== null && s.metric_rank !== undefined && s.n_params > s.metric_rank ? `${s.n_params - s.metric_rank} redundant` : ""],
      ["time", fmtT(s.wall_s), f ? `stop: ${f.stop_reason}` : r.status],
    ];
    $("#l-kpis").innerHTML = kp.map(([k, v, sub]) => `<div class="kpi"><div class="k">${esc(k)}</div><div class="v">${esc(String(v))}</div><div class="s">${esc(sub || "")}</div></div>`).join("");
  }
  // inspector
  if (!s) { $("#i-body").innerHTML = `<div class="empty">waiting for the first step…</div>`; }
  else {
    const sel = s.selection || {}, top = sel.top || [], chosen = new Set(s.chosen || []);
    const mx = Math.max(...top.map((t) => Math.abs(t[1])), 1e-300);
    const o = s.opt, pr = s.prune, fb = s.feedback, d = s.dla || {};
    const facts = [
      ["chosen", (s.chosen || []).join(" + ") || (s.step === 0 ? "start state" : "–")],
      sel.rule ? ["selection", `${sel.rule}${s.n_candidates ? ` over ${s.n_candidates} candidates` : ""}`] : null,
      o ? ["optimiser", `${o.nit ?? "–"} it · ${o.nfev ?? "–"} E · ${o.njev ?? "–"} grad · ${o.units ?? "–"} units`] : null,
      pr && pr.candidate ? ["pruning", `${pr.candidate}: ${pr.removed ? "removed" : pr.undone ? "removed, undone" : "kept"} (value ${fmt(pr.value)}, thr ${fmt(pr.threshold)})`] : null,
      fb ? ["feedback", Object.entries(fb).filter(([, v]) => typeof v === "number").map(([k, v]) => `${k}=${fmt(v)}`).join(" · ")] : null,
      d.status ? ["algebra", `dim ${d.dim ?? "≥" + d.lower_bound} (${d.status}${d.space ? ", " + d.space : ""})${d.block_size ? ` · block ${d.block_size}` : ""}`] : null,
      ...(s.extra ? Object.entries(s.extra).map(([k, v]) => [k, typeof v === "object" ? JSON.stringify(v) : String(v)]) : []),
    ].filter(Boolean);
    $("#i-body").innerHTML = `<div class="stepbar"><button class="btn sm ghost" id="i-prev">‹</button><input type="range" min="0" max="${n - 1}" value="${idx}" id="i-range"><button class="btn sm ghost" id="i-next">›</button><span class="mono">k = ${s.step}/${r.steps[n - 1].step}</span></div>
      ${top.length ? `<div class="lbl-sm" style="margin-bottom:4px">Top candidates (${esc(sel.rule || "score")})</div><div class="cands">${top.slice(0, 10).map((t) => `<div class="cand ${chosen.has(t[0]) ? "chosen" : ""}"><span class="n" title="${esc(t[0])}">${esc(t[0])}</span><span class="b"><i style="width:${(100 * Math.abs(t[1])) / mx}%"></i></span><span class="v">${fmt(t[1])}</span></div>`).join("")}</div>` : `<div class="hint">${s.step === 0 ? "Step 0 is the start state." : "No candidate scores at this step (fixed structure, feedback or random choice)."}</div>`}
      <dl class="facts">${facts.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("")}</dl>`;
    const go = (i) => { i = Math.max(0, Math.min(n - 1, i)); L.step = r.steps[i].step; $("#i-follow").checked = i === n - 1 && r.status === "running"; renderFocus(); };
    $("#i-range").oninput = (e) => go(+e.target.value);
    $("#i-prev").onclick = () => go(idx - 1);
    $("#i-next").onclick = () => go(idx + 1);
  }
  // teaching narration
  const intro = (r.intro || []).map((sec) => sec.level === 0 ? `<h4>${esc(sec.h)}</h4>${sec.p.map((p) => `<p class="faint">${esc(p)}</p>`).join("")}` : sec.level === 1 ? `<h4>${esc(sec.h)}</h4>${sec.p.map((p) => `<p>${esc(p)}</p>`).join("")}` : `<h5>${esc(sec.h)}</h5>${sec.p.map((p) => `<p>${esc(p)}</p>`).join("")}`).join("");
  const steps = r.steps.filter((x) => x.step > 0).map((x) => {
    const ps = r.narr[x.step] || [];
    return `<div class="stp ${s && x.step === s.step ? "cur" : ""}" data-k="${x.step}"><div class="t">Step ${x.step}${x.chosen && x.chosen.length ? " · +" + esc(x.chosen.join(" + ")) : ""}</div>${ps.map((p) => `<p class="${/TARGET REACHED/.test(p) ? "reached" : ""}">${esc(p)}</p>`).join("") || `<p class="faint">E = ${fmt(x.E)}</p>`}</div>`;
  }).join("");
  const stop = r.final ? `<div class="stop"><b>Finished.</b> ${esc(r.stopText || r.final.stop_reason || "")}</div>` : r.error ? `<div class="alert bad"><b>The run failed.</b><pre class="code" style="max-height:200px">${esc(r.error.slice(-1500))}</pre></div>` : "";
  const note = r.replayed ? `<p class="hint">Replayed from the run JSON: the narration is recorded only for runs started with live events (any run started now).</p>` : "";
  const tb = $("#t-body");
  const atBottom = tb.scrollHeight - tb.scrollTop - tb.clientHeight < 40;
  tb.innerHTML = note + intro + steps + stop || `<div class="empty">no narration yet</div>`;
  $$(".stp", tb).forEach((e) => e.onclick = () => { L.step = +e.dataset.k; $("#i-follow").checked = false; renderFocus(); });
  if (follow && atBottom) tb.scrollTop = tb.scrollHeight;
  else { const c = $(".stp.cur", tb); if (c && !follow) c.scrollIntoView({ block: "nearest" }); }
  // circuit
  let ops = [], prevCost = 0;
  const removed = new Set();
  r.steps.forEach((x) => {
    if (x.prune && x.prune.removed && x.prune.candidate) removed.add(x.prune.candidate);
    if ((x.n_cost_layers || 0) > prevCost) ops.push({ name: "H_C", cost: true, k: x.step });
    prevCost = x.n_cost_layers || 0;
    (x.chosen || []).forEach((c) => { if (c !== "reoptimize") ops.push({ name: c, k: x.step }); });
  });
  $("#c-sub").textContent = s ? `${s.n_params} parameters · ${s.n_layers ?? "–"} layers` : "";
  $("#c-body").innerHTML = ops.map((o) => `<span class="op ${o.cost ? "cost" : ""} ${s && o.k === s.step ? "cur" : ""} ${removed.has(o.name) && !o.cost ? "removed" : ""}" data-k="${o.k}" title="added at step ${o.k}">${esc(o.name)}</span>`).join("") || `<span class="hint">The operators appear here as they are added.</span>`;
  $$("#c-body .op").forEach((e) => e.onclick = () => { L.step = +e.dataset.k; $("#i-follow").checked = false; renderFocus(); });
}

/* ------------------------------------------------------------ "now": what runs, which phase, is it progressing */
function whyShort(r) {
  const f = r.final; if (!f) return "";
  const sr = String(f.stop_reason || "");
  if (/optimised/.test(sr) && f.steps <= 1) return "This is a static method: it builds the whole circuit (all its layers) at once and optimises it once, so the run has exactly one step by design. To watch a circuit grow step by step, use an adaptive method (adapt_qaoa, adapt_vqe, ceo_adapt, …) or qaoa_layerwise.";
  if (/max\|g\|/.test(sr) && f.steps === 0) return "Stopped before the first step: every candidate's gradient is zero at the start state, so the method has no direction to grow. This happens with symmetric starts, e.g. ADAPT-VQE (no cost layer) from the uniform superposition on TSP or MaxCut. Use adapt_qaoa, which applies a cost layer first, or a different start state.";
  if (/max\|g\|/.test(sr)) return "Stopped because every candidate's gradient fell below the threshold: converged, or stalled in a local minimum. Compare the energy with E₀ to tell which.";
  if (/budget/.test(sr)) return "Stopped because the measurement budget ran out.";
  if (/time_limit/.test(sr)) return "Stopped at the wall-clock limit you set.";
  if (/p_max|k_max|max_steps/.test(sr)) return "Stopped at the maximum number of steps (p_max).";
  return "";
}
function renderNow() {
  const L = S.live, el = $("#l-now-body");
  if (!el) return;
  const now = Date.now() / 1000 + (L.skew || 0);  // server time (phase timestamps come from the server)
  // the watched folder's job states come with every live poll (1 s): they override the slower global list (2 s), so
  // the top line never says "running" for a job the rest of the card already shows as stopped
  const fresh = new Map((L.jobs || []).map((j) => [j.id, j]));
  const jobs = (S.jobsAll || []).map((j) => fresh.get(j.id) || j).filter((j) => j.state === "running");
  for (const j of L.jobs || []) if (j.state === "running" && !jobs.some((x) => x.id === j.id)) jobs.push(j);
  let top = jobs.length
    ? `<div class="now-jobs"><span class="pulse"></span><b>Running now:</b> ${jobs.map((j) => `<a href="#" class="now-job" data-dir="${esc(j.dir)}" data-tip="experiment ${esc(j.name)}: config ${esc(j.config)}, results in ${esc(j.dir)}. Click to watch it.">${esc(j.name)}</a> <span class="faint">for ${fmtT(j.elapsed_s)}</span>${j.dir === L.dir ? ` <span class="badge">shown below</span>` : ""}`).join(" · ")}</div>`
    : `<div class="now-jobs idle"><b>Nothing is running right now.</b>${L.dir ? ` <span class="faint">Below: the recorded runs in ${esc(L.dir)}.</span>` : ""}</div>`;
  const runs = L.order.map((id) => L.runs[id]);
  const cnt = { running: 0, done: 0, reached: 0, error: 0, stopped: 0 };
  runs.forEach((r) => { if (r.status in cnt) cnt[r.status]++; });
  if (runs.length) top += `<div class="faint now-count" data-tip="Runs found in this folder so far (an experiment's runs appear one by one as they start).">${runs.length} run${runs.length > 1 ? "s" : ""} ${L.extra.length ? `shown from ${L.extra.length + 1} experiments` : "in this folder"}: ${Object.entries(cnt).filter(([, v]) => v).map(([k, v]) => `${v} ${k === "reached" ? "reached the target" : k}`).join(", ")}</div>`;
  let r = L.runs[L.focus];
  let body = "";
  // a launch in this folder that has no run of its own yet: say so instead of showing an older run as current
  const myJob = (L.jobs || []).filter((j) => j.state === "running").slice(-1)[0];
  if (myJob && !runs.some((x) => x.job === myJob)) {
    const tail = (myJob.log_tail || []).filter((x) => x.trim() && !x.startsWith("$")).slice(-1)[0] || "";
    body += `<div class="now-run" id="now-starting"><span class="st running"><span class="pulse" style="display:inline-block;margin-right:4px"></span>starting</span> <b>${esc(myJob.name)}</b> was launched ${fmtT(myJob.elapsed_s)} ago; its runs appear here as soon as they start.</div>
      <div class="hint">Before the first step the run builds the problem and the start state; at 20+ qubits that can take a minute.${runs.length ? " The runs listed below are from earlier launches." : ""}</div>${tail ? `<div class="mono faint now-log" data-tip="last line of the experiment log">${esc(tail.slice(0, 200))}</div>` : ""}`;
    r = null;
  }
  if (r) {
    const lb = runLabel(r), last = r.steps[r.steps.length - 1];
    const stTxt = { running: "running", done: "finished", reached: "finished · target reached", error: "failed", stopped: "stopped" }[r.status] || r.status;
    body += `<div class="now-run"><span class="st ${r.status}">${r.status === "running" ? `<span class="pulse" style="display:inline-block;margin-right:4px"></span>` : ""}${stTxt}</span> <b>${esc(lb.m)}</b>${lb.pool ? ` <span class="faint">${esc(lb.pool)}</span>` : ""} on <b>${esc(lb.p)}</b>${lb.seed !== undefined ? ` <span class="faint">seed ${lb.seed}</span>` : ""} · ${last ? `${last.step} step${last.step === 1 ? "" : "s"} done` : "no step yet"}${deviceBadge(r)}</div>`;
    if (r.fallback && r.status === "running") body += `<div class="alert warn now-fallback">The GPU could not be used (${esc(r.fallback)}), so this run continues on the <b>CPU</b> and will be much slower than estimated. Usually another program holds the GPU memory: free the GPU (VRAM meter above), then Stop and Run again.</div>`;
    const ph = r.phase;
    if (r.status === "running") {
      if (ph && ph.phase) {
        const info = ph.info || {}, inPhase = now - ph.since, quiet = now - (ph.last || ph.since);
        // silence of the RUN = server time of the last reply minus its last event (not page time: if the page loses
        // the server, the run must not look dead)
        const silent = (L.serverAtPoll || now) - r.tLast;
        const lost = L.lastPoll ? Date.now() / 1000 - L.lastPoll : 0;
        let prog = "";
        if (info.total && info.done !== undefined) prog = `<span class="pv-bar now-bar"><i style="width:${(100 * info.done / info.total).toFixed(1)}%"></i></span><span class="mono">${info.done} / ${info.total}</span>`;
        else if (info.total) prog = `<span class="mono">${info.total} candidates</span>`;
        if (info.evals !== undefined) prog += `<span class="mono">evaluation ${info.evals}${info.E !== undefined ? ` · E = ${fmt(info.E)}` : ""}${info.params ? ` · ${info.params} angles` : ""}</span>`;
        if (info.chosen) prog += `<span class="mono faint">${esc(info.chosen)}</span>`;
        const health = lost > 6 ? "warn" : silent > 20 ? "bad" : quiet > 120 ? "bad" : quiet > 15 ? "warn" : "good";
        const htxt = lost > 6 ? `the page has not heard from the GUI server for ${fmtT(lost)} (server busy or restarting); the run itself is probably fine`
          : silent > 20 ? `no sign of life from the run for ${fmtT(silent)}: its process is blocked in one call or has died`
          : quiet > 15 ? `no progress inside this phase for ${fmtT(quiet)} (alive: heartbeat ${fmtT(silent)} ago)`
          : `progressing (last progress ${quiet < 1 ? "<1 s" : fmtT(quiet)} ago)`;
        body += `<div class="now-phase-row"><span class="lbl-sm">phase</span><span class="now-phase" data-phase="${esc(ph.phase)}">${esc(ph.phase)}</span>${info.step !== undefined ? `<span class="faint">of step ${info.step}</span>` : ""}${prog}<span class="faint">for ${fmtT(inPhase)}</span><span class="health ${health}" data-tip="Green: the phase reports progress. Amber/red: nothing reported for a while. Inside one long computation (a Lie-algebra closure, a single huge energy evaluation) that is expected; if it lasts much longer than earlier steps took, the run is probably stuck. Red with no heartbeat: the process is not responding.">${htxt}</span></div>`;
        if (window.PHASE_TEXT && PHASE_TEXT[ph.phase]) body += `<div class="hint now-expl">${esc(PHASE_TEXT[ph.phase])}</div>`;
        if (health !== "good" && last) {
          const durs = r.steps.slice(1).map((x, i) => x.wall_s - r.steps[i].wall_s).filter((x) => x > 0);
          if (durs.length) body += `<div class="hint">For comparison: earlier steps took ${fmtT(Math.min(...durs))}–${fmtT(Math.max(...durs))} each.</div>`;
        }
      } else body += `<div class="hint">Waiting for the run's first progress report…</div>`;
    } else if (r.final) {
      body += `<div class="now-final">${esc(r.stopText || r.final.stop_reason || "")}</div>`;
      const w = whyShort(r);
      if (w) body += `<div class="hint now-expl">${esc(w)}</div>`;
    } else if (r.error) body += `<div class="now-final bad">The run failed; the error is in the narration panel.</div>`;
    else if (r.status === "stopped") body += `<div class="hint now-why-stopped">${esc(whyStopped(r))}</div>`;
  }
  el.innerHTML = top + body;
  $$(".now-job", el).forEach((a) => a.onclick = (e) => { e.preventDefault(); openLive(a.dataset.dir); });
}

function deviceBadge(r) {
  const used = r.header && r.header.backend && r.header.backend.device_used;
  if (r.fallback) return ` <span class="badge warn" data-tip="${esc(r.fallback)}">CPU (GPU not usable)</span>`;
  if (!used) return "";
  return used === "gpu" ? ` <span class="badge" data-tip="the statevector runs on the GPU (CuPy)">on GPU</span>` : ` <span class="badge" data-tip="the statevector runs on the CPU (small problems are faster there)">on CPU</span>`;
}
/* why an unfinished run is no longer written: from the state of the launch (job) it belongs to */
function whyStopped(r) {
  const j = r.job, cur = (S.live.jobs || []).filter((x) => x.state === "running").slice(-1)[0];
  if (cur && j !== cur) return "From an earlier launch of this experiment; it did not finish. The current launch writes its own runs.";
  if (!j) return "This run is not finished and no process writes to it any more (it was stopped, or its process ended).";
  if (j.state === "stopped") return "Stopped with the Stop button. Run again continues the experiment (finished runs are kept).";
  if (j.state === "failed") {
    if (j.returncode === 137 || j.returncode === -9) return "The process was killed by the system (exit code 137), usually because the machine ran out of memory (RAM meter above). Close other runs, then Run again.";
    return `The process ended with exit code ${j.returncode}; the log button above shows why.`;
  }
  if (j.state === "done") return "The experiment ended without finishing this run (see the log).";
  return "This run is not finished and no process writes to it any more.";
}

/* ================================================================== MACHINE */
async function pollSystem() {
  let r;
  try { r = await api.get(`/api/system?since=${S.sys.last}`); } catch (e) { return; }
  if (!r || !r.t) return;
  S.sys.latest = r;
  for (const h of r.history || []) if (h.t > S.sys.last) { S.sys.hist.push(h); S.sys.last = h.t; }
  if (S.sys.hist.length > 600) S.sys.hist.splice(0, S.sys.hist.length - 600);
  const g = (r.gpus || [])[0];
  const setBar = (id, pct, txt) => { const b = $("#" + id); b.style.width = Math.min(100, pct || 0) + "%"; b.parentElement.className = "bar" + (pct > 90 ? " crit" : pct > 70 ? " hot" : ""); $("#" + id + "-v").textContent = txt; };
  setBar("m-cpu", r.cpu, `${fmt(r.cpu)}% · ${r.cpu_per_core.length} cores`);
  setBar("m-ram", (100 * r.mem_used_gb) / r.mem_total_gb, `${r.mem_used_gb.toFixed(1)} / ${r.mem_total_gb.toFixed(0)} GB`);
  if (g) {
    setBar("m-gpu", g.util, `${fmt(g.util)}%${g.temp_c ? ` · ${fmt(g.temp_c)}°C` : ""}`);
    setBar("m-vram", (100 * g.mem_used_mb) / g.mem_total_mb, `${(g.mem_used_mb / 1024).toFixed(1)} / ${(g.mem_total_mb / 1024).toFixed(0)} GB`);
  } else { setBar("m-gpu", 0, "no GPU"); setBar("m-vram", 0, "–"); }
  if ($("#view-live").classList.contains("active") || !$("#drawer").classList.contains("hidden")) renderMachine();
}
function machineSeries() {
  const now = S.sys.latest ? S.sys.latest.t : Date.now() / 1000;
  const h = S.sys.hist.filter((x) => now - x.t <= 300);
  const pal = PALETTE[theme()];
  const s = [{ id: "cpu", name: "CPU", color: pal[0], pts: h.map((x) => [x.t - now, x.cpu]), markLast: true }];
  if (h.some((x) => x.gpu !== null && x.gpu !== undefined)) s.push({ id: "gpu", name: "GPU", color: pal[1], pts: h.map((x) => [x.t - now, x.gpu]) });
  return s;
}
function renderMachine() {
  const r = S.sys.latest;
  if (!r) return;
  const g = (r.gpus || [])[0];
  $("#mc-sub").textContent = `${r.cpu_per_core.length} cores${g ? " · " + g.name.replace("NVIDIA GeForce ", "") : ""}`;
  S.mc.update(machineSeries(), { refs: [{ y: 100 }, { y: 0 }] });
  $("#mc-cores").innerHTML = r.cpu_per_core.map((c, i) => `<div class="core" title="core ${i}: ${c}%"><i style="height:${c}%;opacity:${0.35 + c / 160}"></i><span>${c}</span></div>`).join("");
  $("#mc-gpu").innerHTML = g ? [["GPU", `${fmt(g.util)}%`], ["VRAM", `${(g.mem_used_mb / 1024).toFixed(1)} GB`], ["temp", g.temp_c !== null ? `${fmt(g.temp_c)}°C` : "–"], ["power", g.power_w !== null ? `${fmt(g.power_w)} W` : "–"]].map(([k, v]) => `<div class="kpi"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("") : `<div class="hint">no NVIDIA GPU visible</div>`;
  if (!$("#drawer").classList.contains("hidden") && $("#drawer").dataset.kind === "machine") renderMachineDrawer();
}
function renderMachineDrawer() {
  const r = S.sys.latest;
  if (!r) return;
  const procs = r.procs || [];
  $("#drawer-body").innerHTML = `<div class="stack">
    <div class="lbl-sm">CPU and GPU utilisation, last 5 minutes</div><div class="chart" style="height:180px" id="md-chart"></div>
    <div class="lbl-sm">Per core</div><div class="cores">${r.cpu_per_core.map((c, i) => `<div class="core" title="core ${i}"><i style="height:${c}%;opacity:${0.35 + c / 160}"></i><span>${c}</span></div>`).join("")}</div>
    <div class="lbl-sm">hpcqc processes (runs from here or from a terminal)</div>
    ${procs.length ? `<table class="tbl procs"><tr><th>pid</th><th>what</th><th class="r">CPU %</th><th class="r">RAM MB</th><th class="r">GPU MB</th><th class="r">running</th></tr>${procs.map((p) => `<tr><td>${p.pid}</td><td class="mono">${esc(p.label)}</td><td class="r">${fmt(p.cpu)}</td><td class="r">${fmt(p.rss_mb)}</td><td class="r">${p.gpu_mem_mb ?? "–"}</td><td class="r">${fmtT(p.since_s)}</td></tr>`).join("")}</table>` : `<div class="hint">none running</div>`}
    <div class="hint">Load average ${r.load ? r.load.join(" / ") : "–"} · RAM ${r.mem_used_gb} of ${r.mem_total_gb} GB. Under WSL the GPU driver does not report per-process GPU memory.</div></div>`;
  const c = new LineChart($("#md-chart"), { xLabel: "s ago", yFmt: (v) => fmt(v) + "%", xFmt: (v) => fmt(-v) });
  c.update(machineSeries(), { refs: [{ y: 100 }, { y: 0 }] });
}

/* ---------------------------------------------------------------- collapsible cards (the Runs lists of Live and Results) */
function initCollapsibles() {
  const saved = JSON.parse(localStorage.getItem("hpcqc-collapsed") || "{}");
  $$("[data-collapse]").forEach((b) => {
    const card = document.getElementById(b.dataset.collapse), h = $(".hd h2", card);
    const apply = (on) => {
      card.classList.toggle("collapsed", on);
      b.textContent = on ? "▸" : "▾"; b.title = on ? "show the runs" : "hide the runs";
      if (card.id === "l-runs-card") card.closest(".live-grid").classList.toggle("runs-off", on);  // the charts take the room
    };
    const toggle = () => { const on = !card.classList.contains("collapsed"); saved[card.id] = on; localStorage.setItem("hpcqc-collapsed", JSON.stringify(saved)); apply(on); };
    apply(!!saved[card.id]);
    b.onclick = (e) => { e.stopPropagation(); toggle(); };
    h.onclick = toggle; h.classList.add("clickable");
  });
}

/* ================================================================== RESULTS */
const TRASH = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 6h18M8 6V4h8v2M6 6l1 14h10l1-14M10 11v6M14 11v6"/></svg>';
async function deleteExperiment(dir, n) {
  if (!confirm(`Delete the experiment "${dir.replace(/^results\//, "")}" (${n} run${n === 1 ? "" : "s"})?\n\nThe folder is moved to results/_deleted/; you can restore it from there, or empty that folder to free the space.`)) return;
  try { const r = await api.post("/api/delete_experiment", { dir }); toast(`moved to ${r.moved_to}`); }
  catch (e) { toast("delete: " + e.message, true); return; }
  S.results.sel.delete(dir);
  S.results.dirs = S.results.dirs.filter((d) => d.dir !== dir);
  $("#r-sel").textContent = S.results.sel.size ? `${S.results.sel.size} selected` : "";
  if (S.live.dir === dir) Object.assign(S.live, { dir: "", runs: {}, order: [], focus: null, dirty: true });
  S.live.extra = S.live.extra.filter((d) => d !== dir);
  S.results.dirsKey = null;
  renderDirList(); refreshDirs(true);
  if (window.refreshExploreDirs) window.refreshExploreDirs(true);
}
function initResults() {
  $("#r-by").innerHTML = ["problem", "method", "pool", "seed", "optimizer"].map((b) => `<span class="chip ${S.results.by.includes(b) ? "on" : ""}" data-b="${b}">${b}</span>`).join("");
  $$("#r-by .chip").forEach((c) => c.onclick = () => { const b = c.dataset.b, by = S.results.by; by.includes(b) ? by.splice(by.indexOf(b), 1) : by.push(b); c.classList.toggle("on"); autoCompare(); });
  $("#r-where").addEventListener("keydown", (e) => { if (e.key === "Enter") compareResults(); });
  $("#r-search").oninput = renderDirList;
  $("#r-go").onclick = compareResults;
  $("#r-figs").onclick = makeFigures;
  $("#r-open-live").onclick = () => { const d = [...S.results.sel]; if (d.length !== 1) return toast("tick exactly one folder", true); openLive(d[0]); };
}
function renderDirList() {
  const q = ($("#r-search").value || "").toLowerCase();
  const ds = S.results.dirs.filter((d) => !q || d.dir.toLowerCase().includes(q));
  $("#r-dirs").innerHTML = ds.map((d) => `<label class="dir"><input type="checkbox" data-d="${esc(d.dir)}" ${S.results.sel.has(d.dir) ? "checked" : ""}><span class="p" title="${esc(d.dir)}">${d.running ? "● " : ""}${esc(d.dir.replace(/^results\//, ""))}</span><span class="faint">${Math.max(d.runs, d.live)}</span>${d.running ? `<span class="del off" title="running: stop it before deleting">${TRASH}</span>` : `<button class="del" data-del="${esc(d.dir)}" data-n="${Math.max(d.runs, d.live)}" title="delete: move to results/_deleted/">${TRASH}</button>`}</label>`).join("") || `<div class="empty">no result folders</div>`;
  $$("#r-dirs .del[data-del]").forEach((b) => b.onclick = (e) => { e.preventDefault(); e.stopPropagation(); deleteExperiment(b.dataset.del, +b.dataset.n); });
  $$("#r-dirs input").forEach((i) => i.onchange = () => { i.checked ? S.results.sel.add(i.dataset.d) : S.results.sel.delete(i.dataset.d); $("#r-sel").textContent = S.results.sel.size ? `${S.results.sel.size} selected` : ""; autoCompare(); });
}
/* the page's names for the columns of `hpcqc results` / `compare` (the CLI keeps the short ones), with explanations */
const COLS = {
  problem: ["problem", "The problem instance the runs solve."],
  method: ["method", "The method (and its settings marked * when changed from the paper's)."],
  pool: ["pool", "The operator pool an adaptive method chooses from."],
  seed: ["seed", "Random seed of the run (start angles, random choices)."],
  optimizer: ["optimizer", "The classical optimiser of the angles."],
  runs: ["runs", "Number of runs in this row (seeds)."],
  "err mHa": ["error (mHa)", "Final energy error to the exact ground energy in milli-Hartree (molecules). Chemical accuracy is 1.6 mHa. In Compare: median over seeds, [25 %, 75 %] quantiles in brackets."],
  err: ["energy error", "Final |E − E₀| in the units of the problem's Hamiltonian. In Compare: median over seeds, [25 %, 75 %] quantiles in brackets."],
  r: ["ratio r", "Final approximation ratio: the expected value of the solution divided by the optimum (1 = optimal). In Compare: median, [25 %, 75 %] in brackets."],
  "P(opt)": ["P(optimal)", "Probability that a measurement at the end gives an optimal solution."],
  "P(feas)": ["P(feasible)", "Probability that a measurement at the end gives a feasible solution (TSP: a valid tour)."],
  "reached %": ["reached target", "Share of the runs that reached the target quality, in %."],
  "hit@step": ["steps to target", "Step at which the run first reached the target (empty: never)."],
  "hit@budget": ["cost to target", "Measurement cost spent until the target was first reached, in budget units (an energy estimate = 1, a gradient component = 2)."],
  budget: ["total cost", "Measurement cost of the whole run, in budget units (an energy estimate = 1, a gradient component = 2)."],
  steps: ["steps", "Steps (growth iterations or layers) the run made."],
  params: ["parameters", "Number of circuit angles at the end."],
  CNOTs: ["CNOTs", "CNOT gates of the final circuit on hardware (all-to-all connectivity, no routing)."],
  "dim g": ["dim g", "Dimension of the Lie algebra of the final circuit's generators (exact)."],
  rank: ["metric rank", "Rank of the circuit's metric (quantum Fisher information): how many independent directions the angles can move the state. Below the parameter count = redundant angles."],
  "wall s": ["time (s)", "Wall-clock time of the run in seconds."],
  stop: ["stopped because", "Why the run ended."],
};
function tableHTML(t, id) {
  const head = (h) => COLS[h] || [h, ""];
  return `<table class="tbl" id="${id}"><tr>${t.headers.map((h, i) => `<th class="${t.aligns[i] === ">" ? "r" : ""}" data-i="${i}"${head(h)[1] ? ` data-tip="${esc(head(h)[1])}"` : ""}>${esc(head(h)[0])}</th>`).join("")}</tr>${t.rows.map((r) => `<tr>${r.map((c, i) => `<td class="${t.aligns[i] === ">" ? "r" : ""}">${esc(c)}</td>`).join("")}</tr>`).join("")}</table>`;
}
function sortable(id, t) {
  let dir = 1;
  $$(`#${id} th`).forEach((th) => th.onclick = () => {
    const i = +th.dataset.i; dir = -dir;
    const key = (c) => { const v = parseFloat(String(c).replace(/[^\d.eE+-]/g, "")); return isNaN(v) ? String(c) : v; };
    t.rows.sort((a, b) => { const x = key(a[i]), y = key(b[i]); return (x > y ? 1 : x < y ? -1 : 0) * dir; });
    $(`#${id}`).outerHTML = tableHTML(t, id); sortable(id, t);
  });
}
/* the tables follow the ticked folders and the grouping by themselves (the Compare button reads them again) */
const autoCompare = debounce(() => {
  if (S.results.sel.size) compareResults();
  else { $("#r-cmp").innerHTML = `<div class="empty">Tick result folders on the left: the table appears here.</div>`; $("#r-runs").innerHTML = ""; $("#r-n").textContent = ""; }
}, 450);
let cmpSeq = 0;
async function compareResults() {
  const dirs = [...S.results.sel], seq = ++cmpSeq;
  if (!dirs.length) return toast("tick at least one result folder", true);
  $("#r-cmp").innerHTML = `<div class="empty">reading ${dirs.length === 1 ? "the runs" : `the runs of ${dirs.length} folders`}… (a large folder the first time takes a few seconds)</div>`;
  try {
    const r = await api.post("/api/results", { dirs, by: S.results.by, where: $("#r-where").value.trim() || null });
    if (seq !== cmpSeq) return;  // the choice changed while this was read
    if (!r.n) { $("#r-cmp").innerHTML = `<div class="empty">no runs found</div>`; $("#r-runs").innerHTML = ""; return; }
    const pi = r.runs.headers.indexOf("problem"), probs = pi < 0 ? [] : [...new Set(r.runs.rows.map((x) => x[pi]))];
    const note = probs.length < 2 ? "" : S.results.by.includes("problem")
      ? `<div class="hint r-note">These runs solve <b>${probs.length} different problems</b>: compare rows of the same problem. Columns that do not apply to a problem stay empty (energy error in mHa for molecules, ratio r for graphs and tours).</div>`
      : `<div class="alert warn r-note">These runs solve <b>${probs.length} different problems</b>, but “problem” is not in <i>group by</i>: each row mixes them, so its medians compare unlike things. Tick “problem”.</div>`;
    $("#r-cmp").innerHTML = note + tableHTML(r.compare, "t-cmp"); sortable("t-cmp", r.compare);
    $("#r-runs").innerHTML = tableHTML(r.runs, "t-runs"); sortable("t-runs", r.runs);
    $("#r-n").textContent = `${r.n} runs`;
    showFigures(r.figures);
  } catch (e) { if (seq === cmpSeq) $("#r-cmp").innerHTML = `<div class="alert bad">${esc(e.message)}</div>`; }
}
function showFigures(figs) {
  $("#r-figures").innerHTML = figs && figs.length ? figs.map((f) => `<a href="/files/${encodeURI(f)}" target="_blank" title="${esc(f)}"><img src="/files/${encodeURI(f)}?t=${Date.now()}" loading="lazy"></a>`).join("") : `<div class="empty">No figures yet: “Make figures” draws the standard dashboards.</div>`;
}
async function makeFigures() {
  const dirs = [...S.results.sel];
  if (!dirs.length) return toast("tick at least one result folder", true);
  $("#r-figures").innerHTML = `<div class="empty">drawing…</div>`;
  try { const r = await api.post("/api/figures", { dirs }); showFigures(r.figures); } catch (e) { $("#r-figures").innerHTML = `<div class="alert bad">${esc(e.message)}</div>`; }
}

/* ================================================================== shell */
function openDrawer(title, html, kind) {
  $("#drawer-title").textContent = title; $("#drawer-body").innerHTML = html; $("#drawer").dataset.kind = kind || "";
  $("#drawer").classList.remove("hidden"); $("#drawer-bg").classList.remove("hidden");
}
function closeDrawer() { $("#drawer").classList.add("hidden"); $("#drawer-bg").classList.add("hidden"); }
function switchView(v) {
  $$("nav.tabs button").forEach((b) => b.classList.toggle("active", b.dataset.view === v));
  $$(".view").forEach((s) => s.classList.toggle("active", s.id === "view-" + v));
  if (location.hash.slice(1) !== v) history.replaceState(null, "", "#" + v);
  if (v === "live") { S.live.dirty = true; renderLive(); renderMachine(); }
  if (v === "results") refreshDirs().then(() => refreshDirs(true));  // instant from the server's last scan, then a new scan
  if (v === "explore") { window.refreshExploreDirs?.().then(() => window.refreshExploreDirs(true)); window.renderExplore?.(); }
}
async function pollJobs() {
  try { S.jobsAll = await api.get("/api/jobs"); } catch (e) { return; }
  $("#live-dot").classList.toggle("hidden", !S.jobsAll.some((j) => j.state === "running"));
}
async function main() {
  const saved = localStorage.getItem("hpcqc-theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  document.documentElement.dataset.theme = saved;
  $("#theme").onclick = () => { const t = theme() === "dark" ? "light" : "dark"; document.documentElement.dataset.theme = t; localStorage.setItem("hpcqc-theme", t); S.live.dirty = true; renderLive(); renderMachine(); };
  $$("nav.tabs button").forEach((b) => b.onclick = () => switchView(b.dataset.view));
  window.addEventListener("hashchange", () => { const v = location.hash.slice(1); if (["configure", "live", "results", "explore"].includes(v)) switchView(v); });
  $("#drawer-close").onclick = closeDrawer; $("#drawer-bg").onclick = closeDrawer;
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeDrawer(); });
  $("#meters").onclick = () => { openDrawer("Machine", "", "machine"); renderMachineDrawer(); };
  initLive(); initResults(); initCollapsibles();
  const tab = location.hash.slice(1);
  if (["live", "results", "explore"].includes(tab)) switchView(tab);  // show the tab of the address at once, fill it after
  refreshDirs();
  const linked = new URLSearchParams(location.search).get("dir");  // deep link: ?dir=<result folder> opens it in Live
  if (linked) openLive(linked);
  const cmp = new URLSearchParams(location.search).get("cmp");  // ?dir=A&cmp=B,C overlays B and C on A
  if (linked && cmp) setExtra(cmp.split(",").filter(Boolean));
  try { await initConfigure(); } catch (e) { toast("could not load the catalogue: " + e.message, true); }
  // background polling never throws into the page: a server that is away or restarting is shown in the banner
  const every = (ms, f) => setInterval(() => { Promise.resolve().then(f).catch(() => {}); }, ms);
  const tick = (ms, f) => every(ms, () => { if (!document.hidden) return f(); });  // a hidden tab asks for nothing
  pollSystem().catch(() => {}); tick(1000, pollSystem);
  tick(1000, liveTick);
  tick(2000, pollJobs);
  const listShown = () => $("#view-live").classList.contains("active") || $("#view-results").classList.contains("active");
  tick(8000, () => { if (listShown() && document.activeElement !== $("#l-dir")) return refreshDirs(); });
  document.addEventListener("visibilitychange", () => { if (!document.hidden) { pollJobs(); if (listShown()) refreshDirs(); } });
}
main();
