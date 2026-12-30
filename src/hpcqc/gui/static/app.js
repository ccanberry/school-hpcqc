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
  yamlMode: false, device: "auto", engine: "numpy",
  // runs: every loaded run, keyed "<folder>::<run id>"; picked: the runs in the graphs (any folder), in the order added;
  // feeds: per folder what the page has read so far; focus: the active run (the detail panels show it)
  live: { dir: null, feeds: {}, runs: {}, order: [], picked: [], slots: {}, auto: null, dropped: new Set(), cleared: false, focus: null, focusPinned: false, step: null, metric: "auto", jobs: [], dirty: true },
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
/* the classical optimizers: [key, plain name, explanation, default] per setting (core/optim.py) */
const _SLOPE = ["gtol", "Stop when the slope is below", "Smaller = more exact angles, more iterations.", 1e-5], _IT = (n) => ["maxiter", "Most iterations", "", n];
const OPTIMIZER = {
  bfgs: { title: "BFGS (recommended)", text: "Uses the exact gradient and learns the curvature. Fast and precise in a noiseless simulation.", fields: [_SLOPE, _IT(500)] },
  lbfgsb: { title: "L-BFGS-B", text: "BFGS with little memory, for several hundred angles.", fields: [_SLOPE, _IT(500)] },
  cg: { title: "Conjugate gradient", text: "Uses the gradient, without the curvature.", fields: [_SLOPE, _IT(500)] },
  "nelder-mead": { title: "Nelder-Mead", text: "No gradients; slow from about ten angles up. Used by the ADAPT-QAOA paper.", fields: [_IT(2000)] },
  cobyla: { title: "COBYLA", text: "No gradients; common on real quantum computers.", fields: [_IT(2000)] },
  powell: { title: "Powell", text: "No gradients; optimises one direction after another.", fields: [_IT(2000)] },
  adam: { title: "Adam", text: "Small gradient steps with adaptive size, known from neural networks.", fields: [["lr", "Step size (learning rate)", "", 0.05], ["epochs", "Number of steps", "", 200]] },
  sgd: { title: "Gradient descent", text: "Plain steps along the gradient.", fields: [["lr", "Step size (learning rate)", "", 0.05], ["epochs", "Number of steps", "", 200]] },
  spsa: { title: "SPSA", text: "Estimates the gradient from two energies; made for noisy quantum computers.", fields: [["a", "Step size", "", 0.1], ["c", "Size of the test shift", "", 0.1], ["epochs", "Number of steps", "", 200]] },
};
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

/* ================================================================== CONFIGURE: a five-step flow
   1 method → 2 problem → 3 resources → 4 plots & scope → 5 review & run.  A summary on the right shows the choices. */
const STEPS = ["method", "problem", "hyper", "run", "review"];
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
  if (saved && saved.charts) CHARTS.forEach((c) => { if (!(saved.known || CHARTS.map((x) => x.id).filter((x) => !NEW_CHARTS.includes(x))).includes(c.id)) S.scope.charts.add(c.id); });
  // method step
  $("#m-task").innerHTML = [["", "any problem"], ["vqe", "molecules & spins (VQE)"], ["qaoa", "MaxCut & TSP (QAOA)"]].map(([k, v]) => `<button data-t="${k}" class="${k === "" ? "on" : ""}">${v}</button>`).join("");
  $$("#m-task button").forEach((c) => c.onclick = () => { S.mtask = c.dataset.t || null; $$("#m-task button").forEach((x) => x.classList.toggle("on", x === c)); renderMethodList(); });
  $("#m-fams").innerHTML = `<button data-f="" class="on">all</button>` + Object.entries(S.cat.families).map(([k, v]) => `<button data-f="${k}" title="${esc(v)}">${esc(v.split(/[(:]/)[0].trim())}</button>`).join("");
  $$("#m-fams button").forEach((c) => c.onclick = () => { S.fam = c.dataset.f || null; $$("#m-fams button").forEach((x) => x.classList.toggle("on", x === c)); renderMethodList(); });
  $("#m-search").oninput = renderMethodList;
  $("#m-variants").onchange = renderMethodList;
  $("#m-import").onclick = importMethod;
  $("#m-file").onchange = async (e) => { const f = e.target.files[0]; e.target.value = ""; if (f) sendMethod(f.name, await f.text()); };
  // problem step
  $("#p-search").oninput = renderPresets;
  $("#p-all").onchange = renderPresets;
  $("#p-type").innerHTML = `<option value="">problem type…</option>` + Object.keys(S.cat.problem_types).map((t) => `<option>${t}</option>`).join("");
  $("#p-add-custom").onclick = () => { const t = $("#p-type").value; if (t) addProblem({ type: t }); };
  if (window.initBuilder) initBuilder((spec) => { addProblem(spec); S.problems[S.problems.length - 1].open = false; renderProblems(); toast(`added ${describeSpec(spec)} to the problems`); });
  // resources step
  $("#c-seeds").innerHTML = [...S.cat.seeds_policies, "null"].map((s) => `<option value="${s}" ${s === "learn" ? "selected" : ""}>${{ learn: "learning: 9000 and up", calib: "calibration: 1090 to 1099", test: "test: 2000 and up", null: "any (no check)" }[s] || s}</option>`).join("");
  $("#c-opt").innerHTML = Object.entries(OPTIMIZER).map(([k, o]) => `<option value="${k}">${o.title}</option>`).join("");
  S.opt = { name: "bfgs", edits: {} };
  $("#c-opt").onchange = () => { S.opt = { name: $("#c-opt").value, edits: {} }; renderOptimizer(); changed(); };
  $("#h-reset").onclick = () => { if (!confirm("Set every hyperparameter back to its default?")) return; S.methods.forEach((m) => { m.edits = {}; }); S.opt = { name: "bfgs", edits: {} }; $("#c-opt").value = "bfgs"; renderHyper(); changed(); };
  $$("#c-engine button").forEach((b) => b.onclick = () => { S.engine = b.dataset.v; syncEngine(); changed(); });
  syncEngine();
  $$("#c-device button").forEach((b) => b.onclick = () => { S.device = b.dataset.v; $$("#c-device button").forEach((x) => x.classList.toggle("on", x === b)); changed(); });
  $("#c-seq").onchange = changed;
  $("#c-jobs").oninput = () => { S.jobsTouched = true; $("#c-jobs-v").textContent = $("#c-jobs").value; changed(); };
  // scope step
  applyScopeToLive();

  $("#c-dla").addEventListener("change", () => { if ($("#c-dla").checked) S.scope.charts.add("dla"); else S.scope.charts.delete("dla"); $("#c-dla-more").classList.toggle("hidden", !$("#c-dla").checked); S.methods.forEach(dropUnused); saveScope(); });
  $("#c-noise").addEventListener("change", () => $("#c-noise-more").classList.toggle("hidden", !$("#c-noise").checked));
  $("#c-name").addEventListener("input", () => { S.nameTouched = !!$("#c-name").value.trim(); });
  $("#c-rank").addEventListener("change", () => { if (!$("#c-rank").checked) S.scope.charts.delete("rank"); saveScope(); });
  // everything typed anywhere in the flow updates the summary and the YAML
  $$("#view-configure input, #view-configure select").forEach((e) => { if (!e.closest("#p-selected, #m-selected, #h-body, #o-fields")) e.addEventListener("input", changed); });
  // navigation
  $$("#w-steps li").forEach((li) => li.onclick = () => goStep(+li.dataset.s));
  $("#w-back").onclick = () => goStep(S.w.step - 1);
  $("#w-next").onclick = () => goStep(S.w.step + 1);
  $("#w-reset").onclick = () => { if ((S.methods.length || S.problems.length || S.yamlMode) && !confirm("Start a new experiment? All current choices are cleared.")) return; resetChoices(); };
  $("#btn-run").onclick = run;
  $("#y-edit").onclick = toggleYaml;
  $("#y-import").onclick = () => $("#y-file").click();
  $("#y-file").onchange = async (e) => { const f = e.target.files[0]; e.target.value = ""; if (f) importYaml(f.name, await f.text()); };
  renderMethodList(); renderMethods(); renderProblems(); goStep(0);
  S.defaults = snapshotSettings();
  api.get("/api/presets").then((r) => { S.presetCompat = r; renderPresets(); renderSummary(); }).catch((e) => toast("could not check the presets: " + e.message, true));
}

/* A prepared config (from the experiments folder) runs as its own file, with its results next to it, as long as the
   steps still say the same. Changed, it is an experiment of your own: configs/gui/ and results/. */
const home = () => (S.home && S.home.steps === JSON.stringify(stepsCfg()) ? S.home : null);
const inExperiments = (dir) => /^experiments(\/|$)/.test(String(dir || ""));  // files there are managed in the file browser

/* ---------------------------------------------------------------- navigation */
function stepBlock(i) {
  if (S.yamlMode) return "";  // the file in step 5 defines the experiment
  if (i >= 1 && !S.methods.length) return "pick a method first";
  if (i >= 2 && !S.problems.length) return "pick a problem first";
  return "";
}
function goStep(i) {
  i = Math.max(0, Math.min(STEPS.length - 1, i));
  const why = stepBlock(i);
  if (why) { toast(why, true); return; }
  S.w.step = i;
  if (i >= 2) S.methods.forEach(dropUnused);  // the problem may have changed
  $$(".wz-page").forEach((p) => p.classList.toggle("hidden", +p.dataset.p !== i));
  $$("#w-steps li").forEach((li) => { const s = +li.dataset.s; li.classList.toggle("on", s === i); li.classList.toggle("done", s < i); li.classList.toggle("locked", !!stepBlock(s)); });
  $("#w-back").disabled = i === 0;
  $("#w-next").classList.toggle("hidden", i === STEPS.length - 1);
  $("#btn-run").classList.toggle("hidden", i !== STEPS.length - 1);
  if (i === 1) renderPresets();
  if (i === 2) renderHyper();
  if (i === 3) renderMachineHint();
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
      <span class="tt"><span class="nm">${esc(m.name)}</span>${m.variant ? `<span class="badge var">variant</span>` : ""}${m.plugin ? `<span class="badge t-general">plugin</span>` : ""}<span class="tick">✓</span></span>
      <span class="ds">${docHtml(m)}</span><span class="rf row"><span>${esc(refText(m.reference))}</span><span class="spacer"></span><span class="badge t-${m.task}" title="${esc(taskOf(m).tip)}">${taskOf(m).badge}</span></span></button>`;
  }
  $("#m-list").innerHTML = html || `<div class="empty">no method matches</div>`;
  $$("#m-list .tile").forEach((e) => e.onclick = () => pickMethodTile(e.dataset.m));
}
/* after a run was started or a config loaded, the first click on a method asks: a new experiment, or change this one? */
async function pickMethodTile(name) {
  if (S.started) {
    const a = await ask(`You are changing <b>${esc(S.started)}</b>.`, [["new", "New experiment", "clear every choice and start with this method"], ["edit", "Edit it", "keep the choices and add or remove this method"]]);
    if (!a) return;
    if (a === "new") resetChoices();
    S.started = null;
  }
  toggleMethod(name);
}
/* a method of your own: a Python file that registers it. The server checks it in a program of its own first */
async function importMethod() {
  const a = await ask("A method is a <b>Python file</b>. It is checked, kept in the folder <b>plugins/methods</b>, and then works like all others.<br><br>It is a program and can do everything that you can do on this computer. <b>Import only files that you trust.</b>",
    [["file", "Choose a file", "a file ending in .py that registers one or more methods"], ["template", "Download a template", "a short working example to change"]]);
  if (a === "file") $("#m-file").click();
  if (a === "template") { const l = document.createElement("a"); l.href = "/static/method_template.py"; l.download = "my_method.py"; l.click(); }
}
async function sendMethod(name, code, replace) {
  toast(`checking ${name} …`);
  let r;
  try { r = await api.post("/api/import_method", { name, code, replace: !!replace }); } catch (e) { return toast("not imported: " + e.message, true); }
  if (r.exists) {
    if (await ask(`<b>${esc(r.exists)}</b> is there already${r.methods.length ? ` (${esc(r.methods.join(", "))})` : ""}.`, [["yes", "Replace it", "the old file stays as .bak in the same folder"]])) return sendMethod(name, code, true);
    return;
  }
  if (!r.ok) return toast(`not imported: ${r.why}`, true);
  [S.cat, S.presetCompat] = await Promise.all([api.get("/api/catalog"), api.get("/api/presets")]);
  S.compat = {}; S.problems.filter((p) => !p.spec.preset).forEach(fetchCompat); renderPresets(); renderSummary();
  for (const m of S.methods) m.meta = S.cat.methods.find((x) => x.name === m.name) || m.meta;
  $("#m-search").value = r.methods.length === 1 ? r.methods[0] : ""; S.fam = null; S.mtask = null;
  $$("#m-fams button, #m-task button").forEach((b, i) => b.classList.remove("on"));
  $$("#m-fams, #m-task").forEach((g) => g.firstElementChild && g.firstElementChild.classList.add("on"));
  renderMethodList();
  toast(`imported: ${r.methods.join(", ")} (${r.file})`);
}
function ask(html, options) {
  return new Promise((done) => {
    const bg = document.createElement("div"); bg.className = "ask-bg";
    bg.innerHTML = `<div class="ask card"><div class="bd"><p>${html}</p><div class="ask-opts">${options.map(([v, label, hint], i) => `<button class="btn ${i === 0 ? "primary" : ""}" data-v="${v}" title="${esc(hint || "")}">${esc(label)}</button>`).join("")}<button class="btn ghost" data-v="">Cancel</button></div>
      ${options.map(([, label, hint]) => hint ? `<div class="hint"><b>${esc(label)}:</b> ${esc(hint)}</div>` : "").join("")}</div></div>`;
    const close = (v) => { bg.parentNode && bg.parentNode.removeChild(bg); document.removeEventListener("keydown", key); done(v); };
    const key = (e) => { if (e.key === "Escape") close(""); };
    bg.onclick = (e) => { if (e.target === bg) close(""); };
    bg.querySelectorAll("button").forEach((b) => b.onclick = () => close(b.dataset.v));
    document.addEventListener("keydown", key);
    document.body.appendChild(bg); bg.querySelector("button").focus();
  });
}
/* run settings as the page started (restored by "New experiment") */
const SETTING_IDS = ["#c-name", "#c-seeds", "#c-mseeds", "#c-plots", "#c-dla", "#c-dla-worker", "#c-dla-cap", "#c-dla-dev", "#c-rank", "#c-monitor", "#c-noise", "#c-noise-p2", "#c-noise-p1", "#c-noise-ro", "#c-noise-b", "#c-noise-steps", "#c-seq", "#c-wall", "#c-budget"];
function snapshotSettings() {
  const out = {};
  for (const id of SETTING_IDS) { const e = $(id); if (e) out[id] = e.type === "checkbox" ? e.checked : e.value; }
  return out;
}
function setSetting(id, v) {
  const e = $(id); if (!e) return;
  if (e.type === "checkbox") e.checked = !!v; else e.value = v === null || v === undefined ? "" : v;
}
/* which program computes every state, energy and slope of a run. PennyLane runs on its own fast CPU simulator */
function syncEngine() {
  const pl = S.engine === "pennylane";
  $$("#c-engine button").forEach((x) => x.classList.toggle("on", x.dataset.v === S.engine));
  $("#c-engine-hint").textContent = pl
    ? "PennyLane computes every state, energy and slope of the run: a second opinion, about 20 times slower with 6 to 10 qubits. Learned methods always use their own program."
    : "The built-in simulator: exact, and fast for small problems.";
  $("#c-device").classList.toggle("off", pl);
}
function syncSettingViews() {
  syncEngine();
  $("#c-dla-more").classList.toggle("hidden", !$("#c-dla").checked);
  $("#c-noise-more").classList.toggle("hidden", !$("#c-noise").checked);
  $$("#c-device button").forEach((x) => x.classList.toggle("on", x.dataset.v === S.device));
  if ($("#c-opt").value !== S.opt.name) $("#c-opt").value = S.opt.name;
}
function leaveYamlMode() {
  if (!S.yamlMode) return;
  S.yamlMode = false;
  $("#y-text").classList.add("hidden"); $("#y-preview").classList.remove("hidden");
  $("#y-edit").textContent = "edit by hand"; $("#y-mode").textContent = "generated from your choices";
}
function resetChoices() {
  S.methods = []; S.problems = []; S.compat = {}; S.opt = { name: "bfgs", edits: {} }; S.device = "auto"; S.engine = "numpy"; S.started = null; S.home = null; S.description = "";
  leaveYamlMode();
  for (const [id, v] of Object.entries(S.defaults || {})) setSetting(id, v);
  S.nameTouched = false;
  syncSettingViews();
  renderMethodList(); renderMethods(); renderPresets(); renderProblems(); changed(); goStep(0);
}
/* a saved config fills steps 1-4 (replacing the current choices). What the steps cannot show stays in the file: the
   server compares both, and if they differ, Run uses the file as it is */
async function applyCfg(cfg, path, text) {  // text: an imported file (it has no path that the server knows)
  const left = [];
  const methods = [];
  for (const e of cfg.methods || []) {
    const meta = S.cat.methods.find((m) => m.name === e.name);
    if (!meta) { left.push(`unknown method ${e.name}`); continue; }
    methods.push({ uid: ++S.uid, name: e.name, meta, edits: Object.assign({}, e.params || {}) });
  }
  const problems = (cfg.problems || []).map((p) => {
    if (p.preset) { const { preset, ...rest } = p; return { uid: ++S.uid, spec: { preset }, edits: rest, info: null, open: Object.keys(rest).length > 0 }; }
    return { uid: ++S.uid, spec: Object.assign({}, p), edits: {}, info: null, open: true };
  });
  resetChoices();
  S.methods = methods; S.problems = problems;
  const seeds = (cfg.methods || []).map((e) => JSON.stringify(e.seeds || null));
  if (new Set(seeds).size > 1) left.push("different seeds per method");
  if ((cfg.methods || [])[0] && cfg.methods[0].seeds) setSetting("#c-mseeds", [].concat(cfg.methods[0].seeds).join(", "));
  const opts = cfg.optimizers || [];
  if (opts.length > 1) left.push(`${opts.length} optimizers (the steps show the first)`);
  if (opts[0] && OPTIMIZER[opts[0].name]) { const { name, ...rest } = opts[0]; S.opt = { name, edits: rest }; }
  else if (opts[0]) left.push(`unknown optimizer ${opts[0].name}`);
  setSetting("#c-name", cfg.name || ""); S.nameTouched = !!cfg.name;
  if ("seeds_policy" in cfg) setSetting("#c-seeds", cfg.seeds_policy === null ? "null" : cfg.seeds_policy);
  const b = cfg.backend || {}, bu = cfg.budget || {}, d = cfg.diagnostics || {}, dla = d.dla || {}, nz = d.noise || {};
  S.engine = b.engine === "pennylane" ? "pennylane" : "numpy";
  S.device = S.engine === "numpy" ? b.device || "auto" : "auto";
  if ("sequential" in b) setSetting("#c-seq", b.sequential);
  setSetting("#c-wall", bu.max_wall_s); setSetting("#c-budget", bu.B);
  if ("enabled" in dla) setSetting("#c-dla", dla.enabled);
  if ("worker" in dla) setSetting("#c-dla-worker", dla.worker);
  if ("time_cap_s" in dla) setSetting("#c-dla-cap", dla.time_cap_s);
  setSetting("#c-dla-dev", dla.backend || "auto");
  if ("metric_rank" in d) setSetting("#c-rank", d.metric_rank);
  if (d.monitor && "enabled" in d.monitor) setSetting("#c-monitor", d.monitor.enabled);
  setSetting("#c-noise", !!nz.enabled);
  for (const [k, id] of [["p2", "#c-noise-p2"], ["p1", "#c-noise-p1"], ["readout", "#c-noise-ro"], ["trajectories", "#c-noise-b"], ["every_step", "#c-noise-steps"]]) if (k in nz) setSetting(id, nz[k]);
  const out = cfg.output || {}, dir = String(out.dir || "").replace(/\/\{name\}$/, "");
  if ("plots" in out) setSetting("#c-plots", out.plots);
  const prepared = inExperiments(path) && inExperiments(dir);
  if (!prepared && dir && dir !== "results") left.push(`output folder ${dir}`);
  S.description = cfg.description || "";
  const known = new Set(["name", "description", "seeds_policy", "problems", "methods", "optimizers", "backend", "budget", "diagnostics", "output"]);
  for (const k of Object.keys(cfg)) if (!known.has(k)) left.push(`setting “${k}”`);
  syncSettingViews();
  S.problems.filter((p) => !p.spec.preset).forEach(fetchCompat);
  S.started = path;
  if (prepared) S.home = { path, dir: out.dir, steps: JSON.stringify(stepsCfg()) };
  renderMethodList(); renderMethods(); renderPresets(); renderProblems(); changed(); goStep(0);
  if (!left.length) try { left.push(...(await api.post("/api/compare_config", { ...(text ? { text } : { path }), cfg: buildCfg() })).differ); } catch (e) { left.push("(not compared: " + e.message + ")"); }
  if (left.length) {  // keep the file as it is: Run uses its text
    toggleYaml(); $("#y-text").value = S.loadedYaml; $("#y-mode").textContent = `loaded ${path}: Run uses this text`;
    toast(`Loaded ${path}. The steps cannot show: ${left.join(", ")}. Run uses the file as it is (step 5, edited by hand).`, true);
  } else toast(`Loaded ${path.replace(/^.*\//, "")}: steps 1–4 are filled. Check them, then Run in step 5.${S.description ? "\n" + S.description : ""}`);
}
function toggleMethod(name) {
  const i = S.methods.findIndex((m) => m.name === name);
  if (i >= 0) S.methods.splice(i, 1);
  else S.methods.push({ uid: ++S.uid, name, meta: S.cat.methods.find((m) => m.name === name), edits: {} });
  renderMethods(); renderMethodList(); changed();
}
/* the picked methods, as a reminder under the list */
function renderMethods() {
  $("#m-selected").innerHTML = S.methods.length ? `<div class="group-title">Picked</div>` + S.methods.map((m) => `<div class="sel-card"><div class="h"><span class="nm">${m.name}</span><span class="faint" style="font-size:11.5px">${esc(refText(m.meta.reference))}</span>${nEdits(m) ? `<span class="badge warn">${nEdits(m)} hyperparameter${nEdits(m) > 1 ? "s" : ""} changed</span>` : ""}<div class="spacer"></div>
      <button class="btn sm ghost" data-ex="${m.name}">how it works</button><button class="btn sm ghost" data-del="${m.name}" title="remove">✕</button></div></div>`).join("") : "";
  $$("#m-selected [data-del]").forEach((b) => b.onclick = () => toggleMethod(b.dataset.del));
  $$("#m-selected [data-ex]").forEach((b) => b.onclick = () => methodPanel(b.dataset.ex, "how"));
  updateNext();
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
    summary: `<div class="mp-doc">${docHtml(m)}</div>
      <dl class="facts"><dt>family</dt><dd>${esc(m.family_name)}</dd><dt>paper</dt><dd>${cite}</dd>
      <dt>runs on</dt><dd>${esc(m.applies.join(", "))}${m.needs.length ? ` <span class="faint">(needs ${esc(m.needs.join(", "))})</span>` : ""}</dd>
      <dt>code</dt><dd>${esc(m.code_source)}</dd>
      ${m.demo.problem ? `<dt>try it on</dt><dd>${esc(m.demo.problem)}${m.demo.look_for ? ` — look for: ${esc(m.demo.look_for)}` : ""}</dd>` : ""}
      ${m.variant ? `<dt>variant</dt><dd>the same loop as its base method with a different pool or rule</dd>` : ""}</dl>
      ${m.how.length ? `<div class="pv-h">In one paragraph</div><p>${mathHtml(m.how[0].text.split(/\n\s*\n/)[0])}</p>` : ""}
      ${m.related.length ? `<div class="pv-h">Related methods (right-click to open)</div>${m.related.map((r) => `<div class="mp-rel" data-method="${esc(r.name)}"><span class="mono">${esc(r.name)}</span> <span class="faint">${docHtml(r)}</span></div>`).join("")}` : ""}`,
    how: m.how.map((h) => `<div class="pv-h">${esc(h.h)}</div><pre class="mp-pre">${mathHtml(h.text)}</pre>`).join("") + `<p class="hint">Assembled from the docstrings of the code that runs this method, so it cannot drift from what runs. Equations and sections refer to the paper.</p>`,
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
/* one-line descriptions as the page shows them */
const docHtml = (m) => (/^Family 4: /.test(m.doc) ? "search with the official code of the paper (needs its adapter)" : mathHtml(m.doc));
const refText = (t) => (/^spec /.test(t) ? "this thesis" : t);
/* A small menu at the mouse: items = [[label, action, "off" | "danger" | "sep"], ...] */
function popupMenu(ev, title, items) {
  ev.preventDefault();
  let menu = $("#ctx-menu");
  if (!menu) {
    menu = document.createElement("div"); menu.id = "ctx-menu"; menu.className = "ctx-menu hidden"; document.body.appendChild(menu);
    document.addEventListener("click", () => menu.classList.add("hidden"));
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") menu.classList.add("hidden"); });
    document.addEventListener("wheel", () => menu.classList.add("hidden"), { passive: true });  // not "scroll": the page redraws lists by itself
  }
  menu.innerHTML = `<div class="ctx-h mono">${esc(title)}</div>` + items.map(([t, , cls, key], i) => (cls === "sep" ? `<div class="ctx-sep"></div>` : `<button data-i="${i}" ${key ? `data-t="${key}"` : ""} class="${cls || ""}" ${cls === "off" ? "disabled" : ""}>${esc(t)}</button>`)).join("");
  menu.classList.remove("hidden");
  menu.style.left = Math.min(ev.clientX, innerWidth - menu.offsetWidth - 8) + "px"; menu.style.top = Math.min(ev.clientY, innerHeight - menu.offsetHeight - 8) + "px";
  $$("button", menu).forEach((b) => b.onclick = (e) => { e.stopPropagation(); menu.classList.add("hidden"); items[+b.dataset.i][1](); });
}
const METHOD_TABS = [["paper", "Paper"], ["summary", "Summary"], ["how", "How it works"], ["params", "Parameters"], ["code", "Code"]];
function methodMenu(ev, name) { popupMenu(ev, name, METHOD_TABS.map(([k, t]) => [t, () => methodPanel(name, k), "", k])); }
function runMenu(ev, id) {
  const L = S.live, r = L.runs[id];
  if (!r) return;
  const lb = runLabel(r), on = L.picked.includes(id), busy = r.status === "running";
  const known = S.cat && S.cat.methods.some((m) => m.name === lb.m);
  popupMenu(ev, `${lb.m} · ${lb.p}`, [
    on ? ["Remove from the graphs", () => unpickRun(id)] : ["Add to the graphs", () => pickRuns([id])],
    ["Show its details", () => pickRuns([id], true)],
    ["", null, "sep"],
    [busy ? "Run again (still running)" : "Run again…", () => runAgain(r.dir, [r]), busy ? "off" : ""],
    lacksDla(r) ? ["Run dim(DLA) now", () => addDla([r])] : [dlaState(r), null, "off"],
    ["Open folder in file browser", () => openFolder(r.dir)],
    ...(inExperiments(r.dir) ? [] : [[busy ? "Delete run (still running)" : "Delete run…", () => deleteRuns([id]), busy ? "off" : "danger"]]),
    ...(known ? [["", null, "sep"], ...METHOD_TABS.map(([k, t]) => [`${t} (${lb.m})`, () => methodPanel(lb.m, k), "", k])] : []),
  ]);
}
function folderMenu(ev, dir) {
  const d = S.results.dirs.find((x) => x.dir === dir);
  // the jobs are asked for every 2 s; the folder list only every 8 s, and not while its box has the focus
  const busy = S.jobsAll ? S.jobsAll.some((j) => j.state === "running" && j.dir === dir) : !!(d && d.running);
  const run = (t, f) => (busy ? [t.replace("…", "") + " (still running)", null, "off"] : [t, f]);
  const n = d ? Math.max(d.runs, d.live) : 0, here = S.live.dir === dir && $("#view-live").classList.contains("active");
  popupMenu(ev, `Folder ${expName(dir)}${n ? ` · ${n} run${n === 1 ? "" : "s"}` : ""}`, [
    ...(here ? [] : [["Open in Live", () => openLive(dir)]]),
    ["Add all its runs to the graphs", () => { if (!S.live.dir) openLive(dir); else { switchView("live"); addFolder(dir); } }],
    ["Show its table in Results", () => { S.results.sel = new Set([dir]); S.results.dirsKey = null; switchView("results"); renderDirList(); autoCompare(); }],
    ["Open in file browser", () => openFolder(dir)],
    ["Copy the folder path", () => navigator.clipboard.writeText(dir).then(() => toast(`copied ${dir}`), () => toast(dir))],
    ["", null, "sep"],
    run("Run dim(DLA) now (runs without it)", () => addDlaFolder(dir)),
    run("Continue its unfinished runs…", () => runAgain(dir)),
    run("Run all its runs again…", () => runAgain(dir, null, true)),
    ...(inExperiments(dir) ? [] : [["", null, "sep"], busy ? ["Delete folder (still running)", null, "off"] : ["Delete folder…", () => deleteExperiment(dir, d ? Math.max(d.runs, d.live) : 0), "danger"]]),
  ]);
}
/* dim(DLA) for finished runs that were made without it (hpcqc add-dla): nothing is run again, only the dim(DLA) graph
   fills, one step after the other, while it is computed. The server keeps a queue: some run, the others wait. */
const dlaItems = (...st) => ((S.dla || {}).items || []).filter((x) => st.includes(x.state));
const dlaItem = (r) => dlaItems("running", "waiting").find((x) => x.dir === r.dir && x.run === r.rid);
const hasDla = (s) => !!(s.dla && s.dla.status);
const lacksDla = (r) => !!(r && r.final && r.steps.length) && !r.hasDla && r.steps.some((s) => !hasDla(s)) && !dlaItem(r);
function dlaState(r) {
  const x = dlaItem(r);
  return x ? `dim(DLA) is ${x.state === "running" ? "being computed" : "waiting in the queue"}` : r.final ? "dim(DLA) is already there" : "dim(DLA): only for finished runs";
}
async function addDlaFolder(dir) {
  if (S.live.dir !== dir || !$("#view-live").classList.contains("active")) openLive(dir);
  if (await queueDla({ [dir]: null })) {
    const t = new Set(dlaItems("running", "waiting").filter((x) => x.dir === dir).map((x) => x.run));
    const show = () => pickRuns(S.live.order.filter((id) => S.live.runs[id].dir === dir && t.has(S.live.runs[id].rid)).slice(0, Math.max(0, MANY_RUNS - S.live.picked.length)));
    if (S.live.order.length) show(); else setTimeout(show, 1500);
  }
}
async function addDla(runs) {
  if (!runs.length) return;
  const by = {};
  runs.forEach((r) => (by[r.dir] = by[r.dir] || []).push(r.rid));
  pickRuns(runs.map((r) => r.id));
  await queueDla(by);
}
async function queueDla(by) {
  let n = 0;
  for (const [dir, rids] of Object.entries(by)) {
    try { const r = await api.post("/api/add_dla", { dir, runs: rids }); S.dla = r; n += r.added.length; }
    catch (e) { toast("dim(DLA) not started: " + e.message, true); }
  }
  if (!n) { toast("nothing to compute: these runs have dim(DLA) already"); return 0; }
  S.scope.charts.add("dla"); saveScope();  // the graph switches itself on
  toast(`${n} run${n === 1 ? "" : "s"} in the dim(DLA) queue: the graph fills step by step`);
  $('#l-charts .chart-card[data-c="dla"]').scrollIntoView({ behavior: "smooth", block: "nearest" });
  S.live.dirty = true; renderLive(); renderQueue();
  return n;
}
async function setQueue(body) {
  try { S.dla = await api.post("/api/dla_jobs", body); } catch (e) { toast("the queue did not change: " + e.message, true); return; }
  S.live.dirty = true; renderLive(); renderQueue();
}
async function pollDla() {
  const before = new Map(dlaItems("running", "waiting").map((x) => [x.id, x]));
  let r;
  try { r = await api.get("/api/dla_jobs"); } catch (e) { return; }
  S.dla = r;
  const L = S.live, over = r.items.filter((x) => before.has(x.id) && !["running", "waiting"].includes(x.state));
  for (const x of over) {
    const run = Object.values(L.runs).find((y) => y.dir === x.dir && y.rid === x.run);
    if (x.state === "done" && run) run.hasDla = true;
    if (x.state === "failed") toast(`dim(DLA) of ${x.method} on ${x.problem}: ${x.note}`, true);
    if (run && run.source === "json") { delete feed(x.dir).offsets[x.run]; delete L.runs[run.id]; }  // no live file: read the JSON again
  }
  if (over.length) {
    if (!dlaItems("running", "waiting").length) toast("dim(DLA): the queue is finished");
    L.lastPoll = 0; L.dirty = true; renderLive();
    if (window.refreshExploreDirs) window.refreshExploreDirs(true);
  }
  renderQueue();
}
/* what runs and what waits: the experiments of every folder and the dim(DLA) computations */
function renderQueue() {
  const jobs = (S.jobsAll || []).filter((j) => j.state === "running"), on = dlaItems("running"), wait = dlaItems("waiting"), exps = (S.dla || {}).experiments || [], L = S.live;
  runButton();
  $("#l-queue-card").classList.toggle("hidden", !(jobs.length + on.length + wait.length + exps.length));
  if (S.dla && document.activeElement !== $("#q-exp")) $("#q-exp").value = String(S.dla.exp_parallel || 1);
  $("#q-sub").textContent = [jobs.length && `${jobs.length} experiment${jobs.length === 1 ? "" : "s"} running`, on.length && `${on.length} dim(DLA) running`, wait.length + exps.length && `${wait.length + exps.length} waiting`].filter(Boolean).join(" · ");
  $("#q-cancel").classList.toggle("hidden", !(wait.length + exps.length));
  if (S.dla && document.activeElement !== $("#q-par")) $("#q-par").value = String(S.dla.parallel);
  const bar = (n, of) => `${n} of ${of} steps<div class="q-bar"><i style="width:${(100 * n / Math.max(1, of)).toFixed(1)}%"></i></div>`;
  const html = jobs.map((j) => `<div class="q-row"><span class="st running"><span class="pulse" style="display:inline-block;margin-right:4px"></span>running</span><span>experiment <a href="#" data-open="${esc(j.dir)}"><b>${esc(expName(j.dir))}</b></a></span><span class="faint">for ${fmtT(j.elapsed_s)}</span><button class="btn sm" data-stop="${esc(j.id)}">stop</button></div>`)
    .concat(on.map((x) => { const r = Object.values(L.runs).find((y) => y.dir === x.dir && y.rid === x.run), n = Math.max(x.step ? x.step + 1 : 0, r ? r.steps.filter(hasDla).length : 0); return `<div class="q-row"><span class="st running"><span class="pulse" style="display:inline-block;margin-right:4px"></span>running</span><span>dim(DLA) of <b>${esc(x.method)}</b> on <b>${esc(x.problem)}</b> <span class="faint">${esc(expName(x.dir))}</span></span><span>${bar(Math.min(n, x.steps), x.steps)}</span><button class="btn sm" data-cancel="${esc(x.id)}">stop</button></div>`; }))
    .concat(exps.map((x, i) => `<div class="q-row wait"><span>waiting ${i + 1}</span><span>experiment <b>${esc(expName(x.dir))}</b></span><span>${i ? `<a href="#" data-first="${esc(x.id)}">run it next</a>` : `<span class="faint">next</span>`}</span><button class="btn sm ghost" data-cancel="${esc(x.id)}">cancel</button></div>`))
    .concat(wait.map((x, i) => `<div class="q-row wait"><span>waiting ${i + 1}</span><span>dim(DLA) of <b>${esc(x.method)}</b> on <b>${esc(x.problem)}</b> <span class="faint">${esc(expName(x.dir))}</span></span><span class="faint">${x.steps} steps</span><button class="btn sm ghost" data-cancel="${esc(x.id)}">cancel</button></div>`)).join("");
  if (html === S.queueHtml) return;
  S.queueHtml = html;
  $("#l-queue").innerHTML = html;
  $$("#l-queue [data-open]").forEach((a) => a.onclick = (e) => { e.preventDefault(); openLive(a.dataset.open); });
  $$("#l-queue [data-first]").forEach((a) => a.onclick = (e) => { e.preventDefault(); setQueue({ first: a.dataset.first }); });
  $$("#l-queue [data-cancel]").forEach((b) => b.onclick = () => setQueue({ cancel: [b.dataset.cancel] }));
  $$("#l-queue [data-stop]").forEach((b) => b.onclick = async () => { if (confirm("Stop this experiment (all its runs)?")) { try { await api.post("/api/stop", { id: b.dataset.stop }); toast("stopping…"); pollJobs(); } catch (e) { toast("could not stop it: " + e.message, true); } } });
}
/* runs: just these, from the beginning; none: the unfinished ones; fresh: all from the beginning */
async function runAgain(dir, runs, fresh) {
  const what = runs ? `Run ${runs.map((r) => { const lb = runLabel(r); return `${lb.m} on ${lb.p}`; }).join(", ")} again?` : fresh ? `Run every run of ${expName(dir)} again from the beginning?` : `Run the unfinished runs of ${expName(dir)}?`;
  if (!confirm(what + (runs || fresh ? "\n\nThe old results move to results/_deleted, so you can still get them back." : "\n\nFinished runs are kept."))) return;
  const L = S.live, others = L.picked.filter((id) => !(L.runs[id] && L.runs[id].dir === dir));
  let r;
  try { r = await api.post("/api/run_again", { dir, runs: runs ? runs.map((x) => x.rid) : null, fresh: !!fresh }); }
  catch (e) { toast("not started: " + e.message, true); return; }
  if (r.queued) { queued(r); return; }
  toast(`started again: ${r.job.config}`);
  pollJobs().catch(() => {});
  if (L.dir !== dir || !runs) { openLive(dir, true); return; }
  // one run of the folder on the page: the other runs stay in the graphs
  for (const x of runs) { forgetRun(x.id); L.dropped.delete(x.id); }
  L.picked = [...others, ...L.picked.filter((id) => L.runs[id] && L.runs[id].dir === dir)];
  L.auto = dir; for (const id of L.order) if (L.runs[id].dir === dir && !L.picked.includes(id)) L.dropped.add(id);
  L.focusPinned = false; L.gen++; L.dirty = true; pollLive();
}
/* ------------------------------------------------ save graphs: files in <experiment>/graphs, white background, with the
   title and the colour key, so that they can go into a document as they are */
const chartTitle = (id) => $(`#l-charts .chart-card[data-c="${id}"] h2`).textContent;
function chartMenu(ev, id) {
  popupMenu(ev, chartTitle(id), [
    ["Save as picture (PNG)", () => saveGraph(id, "png")],
    ["Save as vector graphic (SVG)", () => saveGraph(id, "svg")],
    ["Save the numbers (CSV)", () => saveGraph(id, "csv")],
    ["", null, "sep"],
    ["Save all graphs in one picture", () => saveAllGraphs()],
  ]);
}
function chartSvg(id) {  // -> {text, w, h} or null without data
  const ch = S.charts[id];
  if (!ch || !ch.scale) return null;
  const root = document.documentElement, was = root.dataset.theme;
  root.dataset.theme = "light";  // read the light colours; nothing is painted in between
  const cs = getComputedStyle(root), v = (s) => String(s).replace(/var\((--[\w-]+)\)/g, (_, k) => cs.getPropertyValue(k).trim() || "#000");
  const ink = v("var(--ink-2)"), dark = v("var(--ink)"), line = v("var(--border)"), axis = v("var(--ink-3)");
  root.dataset.theme = was;
  const light = (c) => { const k = PALETTE.dark.indexOf(c); return k >= 0 ? PALETTE.light[k] : c === OTHER.dark ? OTHER.light : c; };
  const { W, H } = ch.scale, key = ch.series.filter((s) => s.pts.some((p) => p[1] !== null && p[1] !== undefined) && !/ \(params\)$/.test(s.name));
  const perRow = Math.max(1, Math.floor(W / 230)), rows = Math.ceil(key.length / perRow), top = 30, h = top + H + 12 + rows * 17 + 6;
  const g = ch.svg.cloneNode(true);
  $$("*", g).forEach((e) => {
    for (const a of ["fill", "stroke"]) if (e.getAttribute(a)) e.setAttribute(a, light(v(e.getAttribute(a))));
    e.removeAttribute("style");
  });
  $$("text", g).forEach((t) => { t.setAttribute("fill", ink); });
  $$(".grid line", g).forEach((t) => t.setAttribute("stroke", line));
  $$(".axis line", g).forEach((t) => t.setAttribute("stroke", axis));
  const k = key.map((s, i) => { const x = 10 + (i % perRow) * ((W - 10) / perRow), y = top + H + 20 + Math.floor(i / perRow) * 17; return `<line x1="${x}" x2="${x + 20}" y1="${y - 4}" y2="${y - 4}" stroke="${light(s.color)}" stroke-width="3"${s.dash ? ` stroke-dasharray="${s.dash}"` : ""}/><text x="${x + 26}" y="${y}" fill="${ink}">${esc(s.name)}</text>`; }).join("");
  const text = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${h}" viewBox="0 0 ${W} ${h}" font-family="Helvetica, Arial, sans-serif" font-size="11"><rect width="${W}" height="${h}" fill="#ffffff"/><text x="10" y="19" font-size="13.5" font-weight="bold" fill="${dark}">${esc(chartTitle(id))}</text><g transform="translate(0 ${top})">${new XMLSerializer().serializeToString(g).replace(/^<svg[^>]*>|<\/svg>$/g, "")}</g>${k}</svg>`;
  return { text, w: W, h };
}
const svgImage = (text) => new Promise((ok, bad) => { const im = new Image(); im.onload = () => ok(im); im.onerror = () => bad(new Error("the browser could not draw the graph")); im.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(text); });
async function toPng(parts, cols) {  // 3 pixels per screen pixel: sharp in print
  const k = 3, w = Math.max(...parts.map((p) => p.w)), hs = [];
  parts.forEach((p, i) => { const r = Math.floor(i / cols); hs[r] = Math.max(hs[r] || 0, p.h); });
  const cv = document.createElement("canvas"); cv.width = w * cols * k; cv.height = hs.reduce((a, b) => a + b, 0) * k;
  const c = cv.getContext("2d"); c.fillStyle = "#fff"; c.fillRect(0, 0, cv.width, cv.height);
  for (let i = 0; i < parts.length; i++) c.drawImage(await svgImage(parts[i].text), (i % cols) * w * k, hs.slice(0, Math.floor(i / cols)).reduce((a, b) => a + b, 0) * k, parts[i].w * k, parts[i].h * k);
  return cv.toDataURL("image/png").split(",")[1];
}
async function storeGraph(name, ext, body) {
  const r = await api.post("/api/save_graph", { dir: S.live.dir || "results", name, ext, ...body });
  toast(`saved: ${r.path}`);
}
async function saveGraph(id, ext) {
  try {
    const ch = S.charts[id], svg = chartSvg(id);
    if (!svg) { toast("this graph has no data yet"); return; }
    if (ext === "png") await storeGraph(chartTitle(id), ext, { base64: await toPng([svg], 1) });
    else if (ext === "svg") await storeGraph(chartTitle(id), ext, { text: svg.text });
    else {
      const q = (x) => (/[",\n]/.test(String(x ?? "")) ? `"${String(x).replace(/"/g, '""')}"` : x ?? "");
      const rows = [["experiment", "run_id", "line", CHARTS.find((c) => c.id === id).x, chartTitle(id), "only_lower_bound"]];
      for (const s of ch.series) { const r = S.live.runs[s.run] || {}; s.pts.forEach((p, i) => { if (p[1] !== null && p[1] !== undefined) rows.push([expName(r.dir), r.rid, s.name, p[0], p[1], s.lower && s.lower.has(i) ? 1 : 0]); }); }
      await storeGraph(chartTitle(id), ext, { text: rows.map((r) => r.map(q).join(",")).join("\n") + "\n" });
    }
  } catch (e) { toast("not saved: " + e.message, true); }
}
async function saveAllGraphs() {
  const ids = CHARTS.map((c) => c.id).filter((id) => !$(`#l-charts .chart-card[data-c="${id}"]`).classList.contains("hidden")), parts = ids.map(chartSvg).filter(Boolean);
  if (!parts.length) { toast("nothing to save: the graphs have no data yet"); return; }
  try { await storeGraph("all graphs", "png", { base64: await toPng(parts, parts.length > 1 ? 2 : 1) }); } catch (e) { toast("not saved: " + e.message, true); }
}
async function openFolder(dir) {
  try { const r = await api.post("/api/open_folder", { dir }); toast(`opening ${r.path}`); }
  catch (e) { toast("could not open the file browser: " + e.message, true); }
}
// right-click on anything that names a method: method tiles, selected-method cards, runs in Live, related lists
document.addEventListener("contextmenu", (ev) => {
  const el = ev.target.closest("[data-m], [data-method], [data-ex], .run-row, .pick");
  if (!el) return;
  if (el.matches(".run-row, .pick")) { runMenu(ev, el.dataset.r || el.dataset.p); return; }
  const name = el.dataset.m || el.dataset.method || el.dataset.ex;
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

/* ---------------------------------------------------------------- step 3: hyperparameters */
const SRC = { paper: ["paper", "src-paper"], code: ["authors' code", "src-code"], ours: ["our choice", "src-ours"] };
const srcBadge = (p) => `<span class="badge ${SRC[p.src][1]}" data-tip="${esc((p.src === "paper" ? "From the paper" : p.src === "code" ? "From the authors' code" : "Not a value of the paper") + (p.note ? ": " + p.note : "."))}">${SRC[p.src][0]}</span>`;
/* "maxcut", "molecule", ... of a chosen problem; the one-hot TSP has other pools than the tour encoding */
function problemKind(p) {
  const s = Object.assign({}, p.spec.preset ? S.cat.presets.find((x) => x.preset === p.spec.preset) : {}, p.spec, p.edits);
  return s.type === "tsp" && s.encoding && s.encoding !== "feasible" ? "onehot" : s.type;
}
const COST_KINDS = new Set(["maxcut", "tsp", "onehot", "ring", "path"]);
const paramValue = (m, name) => (name in m.edits ? m.edits[name] : (m.meta.params.find((p) => p.name === name) || {}).default);
function paramShown(m, p) {
  if (p.name in m.edits) return true;
  if (p.unused || p.name === "seed") return false;
  const kinds = S.problems.map(problemKind), cl = paramValue(m, "cost_layer");
  if (p.scope === "molecule" && kinds.length && !kinds.includes("molecule")) return false;
  if (p.scope === "cost" && (cl === false || (kinds.length && !kinds.some((k) => COST_KINDS.has(k))))) return false;
  return Object.entries(p.when || {}).every(([k, vs]) => vs.some((v) => same(v, paramValue(m, k))));
}
/* why a thesis experiment does not apply to this method with the chosen problems and settings (null: it does) */
function blocked(m, p) {
  if (p.na) return p.na;
  const hit = (p.block || []).find((b) => Object.entries(b.if).every(([k, vs]) => vs.some((v) => same(v, paramValue(m, k)))));
  if (hit) return hit.why;
  const kinds = [...new Set(S.problems.map(problemKind))].filter((k) => S.cat.pools[k]);
  const pool = (k) => paramValue(m, "pool") || S.cat.pools[k].default;
  if (p.name === "gamma0_unit" && kinds.length && !kinds.some((k) => COST_KINDS.has(k))) return "Only for problems with a cost step (MaxCut, tours, rings).";
  if (p.name === "sat_stop" && !$("#c-dla").checked) return "Switch on “dim(DLA) after every step” in Run settings first.";
  if (p.name === "stall_escape" && kinds.length && !kinds.some((k) => S.cat.pools[k].escape.includes(pool(k)))) return "The energy drop has no simple formula for the operators of this pool.";
  if (p.name === "pool_filter" && kinds.length) {
    const r = kinds.map((k) => (S.cat.pools[k].filter || {})[pool(k)]);
    if (!r.includes("some")) return r.includes("none") ? "It would remove every operator of this pool." : r.includes("all") ? "Every operator of this pool already has the symmetry: nothing to remove." : "No symmetry is built in for this kind of problem.";
  }
  return null;
}
/* a setting goes back to its default when the rule it belongs to is switched off, or when it no longer applies */
function dropUnused(m) {
  const off = m.meta.params.filter((p) => p.name in m.edits && (blocked(m, p) || Object.entries(p.when || {}).some(([k, vs]) => !vs.some((v) => same(v, paramValue(m, k))))));
  off.forEach((p) => delete m.edits[p.name]);
  if (off.length) dropUnused(m);
}
const nEdits = (m) => Object.keys(m.edits).length;
function changedText() {
  const n = S.methods.reduce((a, m) => a + nEdits(m), 0) + Object.keys(S.opt.edits).length + (S.opt.name !== "bfgs" ? 1 : 0);
  return n ? `${n} changed` : "all at default";
}
/* the number behind "automatic" for the chosen problems (problems/base.py: default_pmax; grow/adapt.py: eps) */
function autoValue(m, name) {
  if (name !== "p_max" && name !== "eps") return null;
  const vals = S.problems.map((p) => {
    const k = problemKind(p), cl = paramValue(m, "cost_layer"), pool = paramValue(m, "pool");
    if (name === "eps") return (cl === "auto" ? COST_KINDS.has(k) : cl) ? 0.001 : 0.0001;
    if (k === "molecule") return pool === "qubit" ? 80 : 40;
    if (k === "ring" || k === "path") return 3 * (Object.assign({}, p.spec.preset ? S.cat.presets.find((x) => x.preset === p.spec.preset) : {}, p.spec, p.edits).n || 6);
    return k === "tsp" || k === "onehot" ? 60 : 40;
  });
  return vals.length && vals.every((v) => v === vals[0]) ? vals[0] : null;
}
function defaultText(p) {
  if (p.kind === "choice") { const c = p.choices.find(([v]) => same(v, p.default)); return c ? c[1] : showVal(p.default); }
  if (p.kind === "switch") return p.default ? "on" : "off";
  return p.default === null ? (p.auto || "automatic") : showVal(p.default);
}
function paramInput(m, p) {
  const v = paramValue(m, p.name), at = `data-k="${esc(p.name)}"`;
  if (p.kind === "switch") return `<label class="switch"><input type="checkbox" ${at} ${v ? "checked" : ""}><i></i>${v ? "on" : "off"}</label>`;
  if (p.kind === "choice") return `<select class="input" ${at}>${p.choices.map(([c, t], i) => `<option value="${i}" ${same(c, v) ? "selected" : ""}>${esc(t)}</option>`).join("")}${p.choices.some(([c]) => same(c, v)) ? "" : `<option value="x" selected>${esc(showVal(v))}</option>`}</select>`;
  if (p.kind === "pool") {
    const ks = [...new Set(S.problems.map(problemKind))], all = [...new Set(ks.flatMap((k) => (S.cat.pools[k] || { all: [] }).all))].sort();
    return `<select class="input" ${at}><option value="">${esc(p.default === null ? "automatic" : showVal(p.default))}</option>${all.filter((x) => x !== p.default).map((x) => `<option ${x === v ? "selected" : ""}>${esc(x)}</option>`).join("")}</select>`;
  }
  const av = p.default === null ? autoValue(m, p.name) : null;
  return `<input class="input" ${at} value="${p.name in m.edits ? esc(showVal(v)) : p.default === null ? "" : esc(showVal(p.default))}" placeholder="${esc(p.default === null ? (av === null ? "automatic" : `${av} (automatic)`) : showVal(p.default))}">`;
}
function paramRow(m, p) {
  const ch = p.name in m.edits, why = p.group === "extra" || p.na ? blocked(m, p) : null;
  if (why) return `<div class="hp off" data-row="${esc(p.name)}"><div class="hp-l"><b>${esc(p.label)}</b> <code>${esc(p.name)}</code>${p.help ? `<span class="hint">${esc(p.help)}</span>` : ""}</div>
    <div><input class="input" disabled value="not available"></div><div class="hp-d"><span class="hp-n">${esc(why)}</span></div></div>`;
  return `<div class="hp ${ch ? "changed" : ""}" data-row="${esc(p.name)}"><div class="hp-l"><b>${esc(p.label)}</b> <code data-tip="its name in config files and on the command line">${esc(p.name)}</code>${p.help ? `<span class="hint">${esc(p.help)}</span>` : ""}${p.default === null && p.auto && autoValue(m, p.name) === null ? `<span class="hint">${esc(p.auto)}</span>` : ""}</div>
    <div>${paramInput(m, p)}</div>
    <div class="hp-d">${ch ? `<a href="#" data-undo="${esc(p.name)}">back to ${esc(p.default === null && p.kind !== "choice" ? "automatic" : defaultText(p))}</a>` : srcBadge(p) + (p.note ? `<span class="hp-n">${esc(p.note)}</span>` : "")}</div></div>`;
}
function renderHyper() {
  if (!S.methods.some((m) => m.uid === S.htab)) S.htab = S.htab === "opt" ? "opt" : (S.methods[0] || {}).uid;
  const n = S.methods.reduce((a, m) => a + nEdits(m), 0) + Object.keys(S.opt.edits).length + (S.opt.name !== "bfgs" ? 1 : 0);
  $("#h-tabs").innerHTML = S.methods.map((m) => `<button data-h="${m.uid}" class="${S.htab === m.uid ? "on" : ""}">${esc(m.name)}${nEdits(m) ? ` <span class="badge warn">${nEdits(m)}</span>` : ""}</button>`).join("") + `<button data-h="opt" class="${S.htab === "opt" ? "on" : ""}">Optimizer &amp; repeats</button>`;
  $$("#h-tabs button").forEach((b) => b.onclick = () => { S.htab = b.dataset.h === "opt" ? "opt" : +b.dataset.h; renderHyper(); });
  $("#h-reset").classList.toggle("hidden", !n);
  $("#h-opt").classList.toggle("hidden", S.htab !== "opt");
  $("#h-body").classList.toggle("hidden", S.htab === "opt");
  if (S.htab === "opt") { renderOptimizer(); return; }
  const m = S.methods.find((x) => x.uid === S.htab);
  if (!m) return;
  const G = S.cat.param_groups, rows = {};
  dropUnused(m);
  m.meta.params.filter((p) => paramShown(m, p)).forEach((p) => (rows[p.group] = rows[p.group] || []).push(p));
  if (m.meta.not_for.length) rows.extra = [...(rows.extra || []), ...m.meta.not_for];
  const open = new Set($$("#h-body details[open]").map((d) => d.dataset.g));
  const main = Object.keys(G).filter((g) => rows[g] && g !== "extra" && g !== "rules");
  const body = (g) => rows[g].map((p) => paramRow(m, p)).join("");
  $("#h-body").innerHTML = `<div class="hp-top"><span><b class="mono">${esc(m.name)}</b> <span class="faint">${esc(refText(m.meta.reference))}</span></span><span class="spacer"></span><button class="btn sm ghost" id="h-how">how this method works</button></div>`
    + (main.length ? main.map((g) => `<div class="card hp-card"><div class="hd"><h2>${esc(G[g].title)}</h2><span class="sub">${esc(G[g].text)}</span></div><div class="bd">${body(g)}</div></div>`).join("") : `<div class="empty">This method has nothing to set here.</div>`)
    + ["extra", "rules"].filter((g) => rows[g]).map((g) => `<details class="card hp-card" data-g="${g}" ${open.has(g) || rows[g].some((p) => p.name in m.edits) ? "open" : ""}><summary class="hd"><h2>${esc(G[g].title)}</h2><span class="sub">${esc(G[g].text)}</span></summary><div class="bd">${body(g)}</div></details>`).join("")
    + `<div class="hint">Several values in one field make one run each: <code>[0.1, 0.01]</code>.</div>`;
  $("#h-how").onclick = () => methodPanel(m.name, "how");
  const set = (name, v) => { const p = m.meta.params.find((x) => x.name === name); if (v === undefined || same(v, p.default)) delete m.edits[name]; else m.edits[name] = v; dropUnused(m); renderHyper(); changed(); };
  $$("#h-body [data-k]").forEach((el) => el.onchange = () => {
    const p = m.meta.params.find((x) => x.name === el.dataset.k);
    if (p.kind === "switch") set(p.name, el.checked);
    else if (p.kind === "choice") { if (el.value !== "x") set(p.name, p.choices[+el.value][0]); }
    else if (p.kind === "pool") set(p.name, el.value || undefined);
    else {
      const v = parseVal(el.value), num = (x) => typeof x === "number" && (p.kind !== "int" || Number.isInteger(x));
      if (v !== undefined && v !== null && p.kind !== "text" && !(Array.isArray(v) ? v.every(num) : num(v))) { toast(`${p.label}: ${p.kind === "int" ? "a whole number" : "a number"}, please`, true); el.classList.add("bad"); return; }
      set(p.name, v === null ? undefined : v);
    }
  });
  $$("#h-body [data-undo]").forEach((a) => a.onclick = (e) => { e.preventDefault(); set(a.dataset.undo, undefined); });
}
/* methods that set their angles themselves */
function ownAngles(m) {
  if (m.meta.family === 3 || m.meta.family === 4 || paramValue(m, "reopt") === "none") return true;
  return String(paramValue(m, "select") || "").startsWith("geometric") && paramValue(m, "geo_inner") === "qngd";
}
function renderOptimizer() {
  const o = OPTIMIZER[S.opt.name];
  $("#o-text").textContent = o.text;
  $("#o-src").innerHTML = S.opt.name === "bfgs" ? srcBadge({ src: "paper", note: "" }) + `<span class="hp-n">ADAPT-VQE, TETRIS and HA-ADAPT use BFGS; ADAPT-QAOA uses Nelder-Mead.</span>` : "";
  $("#o-fields").innerHTML = o.fields.map(([k, label, help, d]) => `<div class="hp ${k in S.opt.edits ? "changed" : ""}"><div class="hp-l"><b>${esc(label)}</b> <code>${k}</code>${help ? `<span class="hint">${esc(help)}</span>` : ""}</div><div><input class="input" data-o="${k}" value="${esc(showVal(k in S.opt.edits ? S.opt.edits[k] : d))}"></div><div class="hp-d">${k in S.opt.edits ? `<a href="#" data-oundo="${k}">back to ${esc(showVal(d))}</a>` : srcBadge({ src: "ours", note: "" }) + `<span class="hp-n">The papers use other limits or name none.</span>`}</div></div>`).join("");
  const own = S.methods.filter(ownAngles).map((m) => m.name);
  $("#o-uses").textContent = own.length ? `Not used by ${own.join(", ")}: ${own.length > 1 ? "they set" : "it sets"} the angles by ${own.length > 1 ? "their" : "its"} own rule.` : "";
  $$("#o-fields [data-o]").forEach((el) => el.onchange = () => {
    const v = parseVal(el.value), d = o.fields.find((f) => f[0] === el.dataset.o)[3];
    if (v !== undefined && typeof v !== "number") { toast("a number, please", true); el.classList.add("bad"); return; }
    if (v === undefined || v === d) delete S.opt.edits[el.dataset.o]; else S.opt.edits[el.dataset.o] = v;
    renderHyper(); changed();
  });
  $$("#o-fields [data-oundo]").forEach((a) => a.onclick = (e) => { e.preventDefault(); delete S.opt.edits[a.dataset.oundo]; renderHyper(); changed(); });
}
/* a name from the choices that is not taken yet, until the user types one */
function autoName() {
  const part = (xs) => (xs.length > 2 ? `${xs[0]}-and-${xs.length - 1}-more` : xs.join("-"));
  const base = `${part(S.methods.map((m) => m.name))}_${part(S.problems.map((p) => String(p.spec.preset || p.spec.name || p.spec.type)))}`.replace(/[^\w.-]+/g, "-").slice(0, 60) || "lab";
  const taken = new Set(S.results.dirs.map((d) => d.dir.toLowerCase()));
  let name = base, k = 2;
  while (taken.has(`results/${name}`.toLowerCase())) name = `${base}_${k++}`;
  return name;
}
function nameHint() {
  const n = $("#c-name").value.trim(), h = home(), to = h ? h.dir.replace("{name}", n) : `results/${n}`;
  const there = S.results.dirs.some((d) => d.dir.toLowerCase() === to.toLowerCase());
  $("#y-cli").textContent = `hpcqc run ${h ? h.path : `configs/gui/${n || "<name>"}.yaml`}`;
  const own = S.home && !h ? ` You changed <code>${esc(S.home.path)}</code>: this is now an experiment of your own, the prepared one stays as it is.` : "";
  $("#c-out-hint").innerHTML = n ? (there ? `<span class="warn-text">${h ? "This prepared experiment has results already: running it here replaces them." : "This name exists already: runs with the same settings replace the old ones. Choose another name to keep both."}</span>` : `Results go to <code>${esc(to)}</code>.`) + own : "";
}

/* ---------------------------------------------------------------- step 4: run settings */
function renderMachineHint() {
  const r = S.sys.latest;
  if (!r) { setTimeout(renderMachineHint, 800); return; }
  const cores = r.cpu_per_core.length, g = (r.gpus || [])[0];
  $("#c-jobs").max = cores;
  if (!S.jobsTouched) { $("#c-jobs").value = Math.min(20, cores); $("#c-jobs-v").textContent = $("#c-jobs").value; }
  $("#r-machine").textContent = `${cores} cores · ${r.mem_total_gb.toFixed(0)} GB RAM${g ? " · " + g.name.replace("NVIDIA GeForce ", "") : " · no GPU"}`;
  $("#c-jobs-hint").textContent = `Each run uses one of your ${cores} cores. Fewer runs leave more room for other programs.`;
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

  const jobs = +$("#c-jobs").value || 1, how = howParallel(v, jobs);
  const dlaOn = $("#c-dla").checked;

  const tip = "Worst case = every run goes to its step limit (p_max / layers) without the stop rule firing; a run that converges or reaches its target stops earlier. Laptop basis (measured wall study), treat as ±2x.";
  const rows = v.runs.slice(0, 40).map((r) => `<tr><td class="mono" data-tip="${esc(r.run_id)}">${esc(r.method)}</td><td>${esc(r.problem)}</td>
      <td class="r" data-tip="${r.qubits_hw ? `on a quantum computer: ${r.qubits_hw} qubits ((n−1)² one-hot + 1 ancilla). Simulated exactly with ${r.dim} tour amplitudes: every other amplitude of that circuit stays exactly 0. ` : ""}${r.qubits ? r.qubits + " qubits, " : ""}state of ${r.dim ?? "?"} amplitudes${r.mem_gb ? `, about ${fmt(r.mem_gb)} GB` : ""}${r.fits === false ? " — does NOT fit the laptop" : ""}">${r.qubits_hw ? `${r.qubits_hw} <span class="faint">(tours ${r.dim})</span>` : r.qubits ?? (r.dim ? "d " + r.dim : "–")}</td>
      <td><span class="badge ${r.device_rec === "gpu" ? "acc" : ""}" data-tip="${esc(r.device_why || "")}">${(r.device_rec || "–").toUpperCase()}</span></td>
      <td class="r" data-tip="worst case without logging dim(DLA): ${r.rounds ?? "?"} steps">${r.t_nodla ? (r.est_label || "≈") + " " + fmtT(r.t_nodla) : "?"}</td>
      <td class="r" data-tip="${esc(r.dla_note || "worst case with the exact Lie-algebra logging on")}">${r.t_dla ? (r.est_label || "≈") + " " + fmtT(r.t_dla) : "?"}</td></tr>`).join("");
  $("#r-est").innerHTML = `<div class="big-num">${v.runs.length}<span> run${v.runs.length === 1 ? "" : "s"}</span></div>
    <div class="est-pair">
      <button class="est-opt ${dlaOn ? "" : "on"}" data-dla="0" data-tip="${esc(tip)}"><div class="lbl-sm"><span class="radio"></span>dim(DLA) off · worst case</div><b>${fmtT(wallTime(v, jobs, "t_nodla"))}</b><span class="faint"> ${how}</span></button>
      <button class="est-opt ${dlaOn ? "on" : ""}" data-dla="1" data-tip="${esc(tip + ({ auto: " The exact Lie-algebra closure starts on the CPU and moves to the GPU when a step takes longer than 3 s.", cpu: " The exact Lie-algebra closure runs on the CPU.", gpu: " The exact Lie-algebra closure runs on the GPU." }[$("#c-dla-dev").value]) + " It is capped per step by the time cap.")}"><div class="lbl-sm"><span class="radio"></span>dim(DLA) on · worst case</div><b>${fmtT(wallTime(v, jobs, "t_dla"))}</b><span class="faint"> ${how}</span></button>
    </div>
    <table class="tbl est-tbl"><tr><th>method</th><th>problem</th><th class="r">qubits</th><th>device</th><th class="r">no DLA</th><th class="r">with DLA</th></tr>${rows}</table>
    ${v.runs.length > 40 ? `<div class="hint">first 40 of ${v.runs.length} runs shown</div>` : ""}
    <div class="hint">Click one of the two to choose. This is the longest it can take (every run goes to its last step); most runs stop earlier.</div>
    ${v.skipped.length ? `<div class="hint" style="margin-top:6px">${v.skipped.length} method × problem pair(s) skipped, for example: ${esc(v.skipped[0])}</div>` : ""}`;

  $$("#r-est .est-opt").forEach((b) => b.onclick = () => setDla(b.dataset.dla === "1"));
}, 300);

function saveScope() { localStorage.setItem("hpcqc-scope", JSON.stringify({ charts: [...S.scope.charts], known: CHARTS.map((c) => c.id) })); applyScopeToLive(); }

/* ---------------------------------------------------------------- summary */
function renderSummary() {
  if (!S.cat || !S.w) return;
  const chip = (t, cls = "") => `<span class="chip static ${cls}">${esc(t)}</span>`;
  const chips = (names) => names.slice(0, 3).map((t) => chip(t)).join("") + (names.length > 3 ? `<span class="faint" title="${esc(names.join(", "))}">+${names.length - 3} more</span>` : "");
  const est = S.w.est, jobs = +$("#c-jobs").value || 1;
  const rows = [
    ["Method", S.methods.length ? chips(S.methods.map((m) => m.name + (Object.keys(m.edits).length ? " *" : ""))) : `<span class="faint">not chosen</span>`, 0],
    ["Problem", S.problems.length ? chips(S.problems.map((p) => (p.spec.preset || p.spec.type) + (Object.keys(p.edits).length ? " *" : ""))) : `<span class="faint">not chosen</span>`, 1],
    ["Hyperparameters", S.methods.length ? (changedText() === "all at default" ? `<span class="faint">all at default</span>` : `<span class="chip static">${changedText()}</span>`) : `<span class="faint">–</span>`, 2],
    ["Run settings", `${S.engine === "pennylane" ? "PennyLane" : S.device === "auto" ? "automatic" : S.device.toUpperCase()} · ${jobs} at a time${$("#c-wall").value ? " · at most " + esc($("#c-wall").value) + " s each" : ""}${$("#c-budget").value ? " · budget " + esc($("#c-budget").value) : ""} · ${[$("#c-dla").checked ? "dim(DLA)" : null, $("#c-rank").checked ? "metric rank" : null].filter(Boolean).join(", ") || "no extra measurements"}`, 3],
  ];
  $("#w-sum").innerHTML = rows.map(([k, v, s]) => `<div class="sum-row" data-s="${s}"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("") +
    `<div class="sum-est">${est && est.ok ? `<div class="big-num">${est.runs.length}<span> run${est.runs.length === 1 ? "" : "s"}</span></div><div class="muted">≈ ${fmtT(wallTime(est, jobs, "est_s"))} wall time</div>` : est && !est.ok ? `<div class="alert bad" title="${esc(est.errors[0] || "")}">${esc(est.errors[0] || "")}</div>` : `<div class="hint">run count and time appear once a method and a problem are chosen</div>`}</div>`;
  $$("#w-sum .sum-row").forEach((r) => r.onclick = () => goStep(+r.dataset.s));
  $("#ws-0").textContent = S.methods.map((m) => m.name).join(", ");
  $("#ws-1").textContent = S.problems.map((p) => p.spec.preset || p.spec.type).join(", ");
  $("#ws-2").textContent = S.methods.length && S.problems.length ? changedText() : "";
  $("#ws-3").textContent = S.methods.length && S.problems.length ? `${S.engine === "pennylane" ? "PennyLane" : S.device === "auto" ? "automatic" : S.device.toUpperCase()}, ${jobs} at a time` : "";
  $("#ws-4").textContent = est && est.ok ? `${est.runs.length} runs` : "";
}

/* ---------------------------------------------------------------- config, validation, run */
function buildCfg() {
  const cfg = stepsCfg(), h = home();
  if (h) cfg.output = { dir: h.dir, ...cfg.output };
  return cfg;
}
function stepsCfg() {
  const num = (id) => { const v = parseVal($(id).value); return typeof v === "number" ? v : null; };
  const cfg = { name: $("#c-name").value.trim() || autoName(), ...(S.description ? { description: S.description } : {}) };
  const sp = $("#c-seeds").value;
  cfg.seeds_policy = sp === "null" ? null : sp;
  cfg.problems = S.problems.map(problemSpec);
  const gseeds = parseSeeds($("#c-mseeds").value);
  cfg.methods = S.methods.map((m) => {
    const e = { name: m.name };
    if (Object.keys(m.edits).length) e.params = Object.assign({}, m.edits);
    if (gseeds) e.seeds = gseeds;
    return e;
  });
  cfg.optimizers = [{ name: S.opt.name, ...Object.fromEntries(OPTIMIZER[S.opt.name].fields.map(([k, , , d]) => [k, k in S.opt.edits ? S.opt.edits[k] : d])) }];
  cfg.backend = { engine: S.engine, device: S.engine === "pennylane" ? "lightning.qubit" : S.device, sequential: $("#c-seq").checked };
  cfg.budget = { B: num("#c-budget"), max_wall_s: num("#c-wall") };
  cfg.diagnostics = {
    dla: { enabled: $("#c-dla").checked, worker: $("#c-dla-worker").checked, time_cap_s: num("#c-dla-cap") ?? 30, ...($("#c-dla-dev").value !== "auto" ? { backend: $("#c-dla-dev").value } : {}) },
    metric_rank: $("#c-rank").checked,
    monitor: { enabled: $("#c-monitor").checked, interval_s: 0.5 },
    ...($("#c-noise").checked ? { noise: { enabled: true, p2: num("#c-noise-p2") ?? 0.001, p1: num("#c-noise-p1") ?? 0.0001, readout: num("#c-noise-ro") ?? 0.01, trajectories: num("#c-noise-b") ?? 200, every_step: $("#c-noise-steps").checked } } : {}),
  };
  cfg.output = { plots: $("#c-plots").checked };
  return cfg;
}
function payload() {
  const base = { jobs: +$("#c-jobs").value || 1, force: true, resume: false };  // force: the estimate was shown; a long run is started, not skipped
  return S.yamlMode ? Object.assign(base, { yaml: $("#y-text").value }) : Object.assign(base, { cfg: buildCfg() });
}
const changed = debounce(async () => {
  if (!S.nameTouched) $("#c-name").value = S.methods.length && S.problems.length ? autoName() : "";
  renderSummary();
  if (S.w && S.w.step >= 2) estimate();
  nameHint();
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
/* one YAML file from anywhere. Its results go to results/<name>: an imported file never writes into an experiment */
async function importYaml(name, text) {
  let r;
  try { r = await api.post("/api/read_yaml", { yaml: text }); } catch (e) { return toast(`could not read ${name}: ${e.message}`, true); }
  fillFrom(r, name, r.yaml);
}
async function loadConfigFile(p) {
  let r;
  try { r = await api.get(`/api/config?path=${encodeURIComponent(p)}`); } catch (e) { return toast("could not load the config: " + e.message, true); }
  fillFrom(r, p);
}
function fillFrom(r, p, text) {
  if ((S.methods.length || S.problems.length) && !confirm(`Replace your current choices with ${p}?`)) return;
  S.loadedYaml = r.yaml;
  if (r.cfg) return applyCfg(r.cfg, p, text);
  // not readable as a config: show the text in step 5
  if (!S.yamlMode) toggleYaml();
  $("#y-text").value = r.yaml;
  $("#y-mode").textContent = `loaded ${p}: Run uses this text`;
  $("#y-box").open = true;
  S.started = p;
  goStep(4);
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
    ${(v.warnings || []).map((w) => `<div class="alert warn" style="margin-top:8px">${esc(w)}</div>`).join("")}
    ${v.skipped.length ? `<details style="margin-top:6px"><summary class="hint">skipped pairs</summary><pre class="code">${esc(v.skipped.join("\n"))}</pre></details>` : ""}`;
}
/* it waits: show the queue, leave the graphs and the open folder as they are */
function queued(r) {
  S.dla = r; switchView("live"); renderQueue();
  $("#l-queue-card").scrollIntoView({ behavior: "smooth", block: "nearest" });
  toast(`${r.name} is number ${r.queued} in the queue: it starts by itself`);
}
/* the Run button says what it will do */
function runButton() {
  const b = $("#btn-run"), full = (S.jobsAll || []).filter((j) => j.state === "running").length >= ((S.dla || {}).exp_parallel || 1);
  const t = full ? " Add to queue" : " Run experiment";
  if (b.lastChild.textContent !== t) b.lastChild.textContent = t;
  b.title = full ? "an experiment is running: this one starts when it is done" : "";
}
async function run() {
  const btn = $("#btn-run"); btn.disabled = true;
  try {
    const r = await api.post("/api/run", payload());
    if (!r.ok) { renderValidation({ ok: false, errors: r.errors }); return; }
    S.started = (r.job && r.job.config) || r.name || "the last experiment";  // the next method click asks: new or edit
    if (r.queued) { queued(r); return; }
    toast(`started: ${r.job.config}`);
    await refreshDirs();
    openLive(r.job.dir, true);  // force: a rerun into the same folder must drop the old runs and offsets
    toast(`watching ${r.job.dir} — the runs appear here as they start`);
  } catch (e) { toast(e.message, true); }
  finally { btn.disabled = false; }
}

/* ================================================================== LIVE */
const CHARTS = [
  { id: "q_step", title: "Quality per step", sub: "click a line to select its run · band: flat · ◆ stuck · ■ stuck from the start", x: "step" },
  { id: "q_budget", title: "Quality against measurement cost", sub: "cost in budget units (an energy estimate = 1, a gradient component = 2), log axis", x: "budget", logX: true },
  { id: "E", title: "Energy ⟨H⟩", sub: "dashed: exact ground energy E₀ · band: flat · ◆ stuck", x: "step" },
  { id: "dla", title: "dim of the Lie algebra", sub: "▲ = lower bound (closure capped / timed out)", x: "step" },
  { id: "rank", title: "Metric rank vs parameters", sub: "solid: rank · dashed: parameters", x: "step" },
  { id: "q_cnots", title: "Quality against circuit CNOTs", sub: "CNOTs of the circuit on hardware (all-to-all, no routing)", x: "CNOTs" },
  { id: "cnots", title: "Circuit cost", sub: "CNOTs on hardware per step (all-to-all, no routing)", x: "step" },
  { id: "opt", title: "Optimizer per step", sub: "iterations of the classical optimizer inside each step · ✕ = it hit its iteration limit or its line search failed", x: "step" },
];
const NEW_CHARTS = ["opt"];  // added after people saved their chart choice: shown once, then remembered
function applyScopeToLive() {
  const sc = S.scope || { charts: new Set(CHARTS.map((c) => c.id)) };
  $$("#l-charts .chart-card").forEach((c) => c.classList.toggle("hidden", !sc.charts.has(c.dataset.c)));
  const pick = $("#l-chartpick");
  if (!pick) return;
  pick.innerHTML = CHARTS.map((c) => `<span class="chip ${sc.charts.has(c.id) ? "on" : ""}" data-c="${c.id}" title="${esc(c.sub)}">${esc(c.title.replace(/ ⟨H⟩/, "").replace(" of the Lie algebra", " g"))}</span>`).join("");
  $$("#l-chartpick .chip").forEach((ch) => ch.onclick = () => {
    if (!S.scope) return;
    S.scope.charts.has(ch.dataset.c) ? S.scope.charts.delete(ch.dataset.c) : S.scope.charts.add(ch.dataset.c);
    saveScope();
    S.live.dirty = true; renderLive();
  });
}
function initLive() {
  const host = $("#l-charts");
  host.innerHTML = `` + CHARTS.map((c) => `<div class="card chart-card" data-c="${c.id}"><div class="hd"><h2>${c.title}</h2><span class="sub">${c.sub}</span><button class="btn sm ghost save-chart" data-save="${c.id}" title="save this graph">save</button></div><div class="bd"><div class="chart" id="ch-${c.id}"></div></div></div>`).join("");
  S.charts = {};
  for (const c of CHARTS) {
    S.charts[c.id] = new LineChart($("#ch-" + c.id), {
      xLabel: c.x, logX: !!c.logX, xInt: c.x === "step",
      onClick: (x, s) => { if (s && s.run) { S.live.focus = s.run; S.live.focusPinned = true; if (c.x === "step") { S.live.step = x; $("#i-follow").checked = false; } S.live.dirty = true; renderLive(); } },
    });
  }
  applyScopeToLive();
  $$("#l-charts .chart-card").forEach((el) => {
    el.oncontextmenu = (e) => chartMenu(e, el.dataset.c);
    $(".save-chart", el).onclick = (e) => { e.stopPropagation(); chartMenu(e, el.dataset.c); };
  });
  $("#l-save-all").onclick = () => saveAllGraphs();

  $("#l-dir").onchange = () => openLive($("#l-dir").value);
  $("#l-metric").onchange = () => { S.live.metric = $("#l-metric").value; S.live.dirty = true; renderLive(); };
  $("#l-plateau").checked = localStorage.getItem("hpcqc-plateau") !== "0";
  $("#l-plateau").onchange = () => { localStorage.setItem("hpcqc-plateau", $("#l-plateau").checked ? "1" : "0"); S.live.dirty = true; renderLive(); };

  $("#l-dla").onclick = () => addDla(S.live.picked.map((id) => S.live.runs[id]).filter(lacksDla));
  $("#q-par").onchange = () => setQueue({ parallel: +$("#q-par").value });
  $("#q-exp").onchange = () => setQueue({ exp_parallel: +$("#q-exp").value });
  $("#q-cancel").onclick = () => setQueue({ cancel: [...dlaItems("waiting"), ...((S.dla || {}).experiments || [])].map((x) => x.id) });
  $("#l-open-dir").onclick = () => openFolder(S.live.dir || "results");
  $("#l-dir").oncontextmenu = (e) => { if (S.live.dir) folderMenu(e, S.live.dir); };
  $("#r-open-dir").onclick = () => openFolder("results");
  $("#l-add-all").onclick = () => pickRuns(S.live.order.filter((id) => S.live.runs[id].dir === S.live.dir));
  $("#l-clear").onclick = () => { const L = S.live; L.picked.forEach((id) => L.dropped.add(id)); L.picked = []; L.focus = null; L.focusPinned = false; L.cleared = true; L.dirty = true; renderLive(); renderNow(); };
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
  $("#l-dir").innerHTML = `<option value="">choose a result folder…</option>` + S.results.dirs.map((d) => `<option value="${esc(d.dir)}" ${d.dir === cur ? "selected" : ""}>${d.running ? "● " : ""}${esc(expName(d.dir))}  (${Math.max(d.runs, d.live)} run${Math.max(d.runs, d.live) === 1 ? "" : "s"})</option>`).join("");
  renderDirList();
}
/* Browse a folder. The runs in the graphs stay. force = an experiment was just started into this folder: the graphs
   show that experiment, and its runs join them as they start. */
function openLive(dir, force) {
  const L = S.live;
  if (dir !== L.dir || force) {
    if (force) { L.picked = []; for (const id of Object.keys(L.runs)) if (L.runs[id].dir === dir) forgetRun(id); delete L.feeds[dir]; }
    const keep = new Set(L.picked);
    for (const id of Object.keys(L.runs)) if (!keep.has(id)) forgetRun(id);
    if (!L.runs[L.focus]) { L.focus = null; L.focusPinned = false; L.step = null; }
    Object.assign(L, { gen: (L.gen || 0) + 1, more: 0, jobs: [], lastPoll: 0, dir, auto: force ? dir : null, dropped: new Set(), cleared: false, dirty: true });
  }
  $("#l-dir").value = dir || "";
  if (dir && $("#l-dir").value !== dir) { const o = document.createElement("option"); o.value = dir; o.textContent = `● ${dir}  (starting…)`; $("#l-dir").prepend(o); $("#l-dir").value = dir; }
  switchView("live");
  pollLive();
}
const feed = (dir) => (S.live.feeds[dir] = S.live.feeds[dir] || { offsets: {}, sigs: {}, jobs: [], t: 0 });
function forgetRun(id) {
  const L = S.live, r = L.runs[id];
  if (r && L.feeds[r.dir]) { delete L.feeds[r.dir].offsets[r.rid]; delete L.feeds[r.dir].sigs[r.rid]; }
  delete L.runs[id]; delete L.slots[id];
  L.order = L.order.filter((x) => x !== id);
}
/* Put runs into the graphs / take them out. The active run is the last one clicked. */
function pickRuns(ids, activate) {
  const L = S.live;
  for (const id of ids) { if (!L.picked.includes(id)) L.picked.push(id); L.dropped.delete(id); }
  if (activate && ids.length) activateRun(ids[ids.length - 1]);
  if (!L.focus) L.focus = L.picked[0] || null;
  L.cleared = false; L.dirty = true; renderLive(); renderNow();
}
function unpickRun(id) {
  const L = S.live, k = L.picked.indexOf(id);
  if (k < 0) return;
  L.picked.splice(k, 1); L.dropped.add(id);
  if (L.focus === id) { L.focus = L.picked[Math.min(k, L.picked.length - 1)] || null; L.focusPinned = false; L.step = null; }
  if (!L.picked.length) L.cleared = true;
  if (L.runs[id] && L.runs[id].dir !== L.dir) forgetRun(id);
  L.dirty = true; renderLive(); renderNow();
}
/* ?cmp=: every run of another folder (up to MANY_RUNS in all) into the graphs */
async function addFolder(dir) {
  const L = S.live;
  try { mergeLive(await api.post("/api/live", { dir, offsets: {}, sigs: {}, slim: true }), dir); } catch (e) { toast(`could not read ${dir}: ${e.message}`, true); return; }
  pickRuns(L.order.filter((id) => L.runs[id].dir === dir).slice(0, Math.max(0, MANY_RUNS - L.picked.length)));
}
function activateRun(id) {
  const L = S.live;
  if (L.focus !== id) { L.step = null; $("#i-follow").checked = true; }
  L.focus = id; L.focusPinned = true;
}
const newRun = (id, rid, dir, source) => ({ id, rid, dir, header: null, steps: [], narr: {}, views: {}, view0: null, phase: null, intro: [], final: null, error: null, source, tLast: 0 });
/* Merge one /api/live reply of folder `dir` into the runs. */
function mergeLive(r, dir) {
  const L = S.live, f = feed(dir);
  f.jobs = r.jobs || []; f.t = Date.now();
  for (const [rid, upd] of Object.entries(r.runs)) {
    f.offsets[rid] = upd.offset;
    if (upd.sig !== undefined) f.sigs[rid] = upd.sig;
    const key = dir + "::" + rid;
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
  try { r = await api.post("/api/live", { dir, offsets: feed(dir).offsets, sigs: feed(dir).sigs, slim: true }); } catch (e) { L.pollFail = (L.pollFail || 0) + 1; renderNow(); return; } finally { L.busy = false; }
  if (L.dir !== dir || L.gen !== gen) { if (L.dir) setTimeout(pollLive, 0); return; }  // the folder changed while the request was out
  L.pollFail = 0; L.lastPoll = Date.now() / 1000; L.serverAtPoll = typeof r.now === "number" ? r.now : L.lastPoll;
  L.jobs = r.jobs || [];
  if (typeof r.now === "number") L.skew = r.now - Date.now() / 1000;  // server clock minus page clock
  mergeLive(r, dir);
  let more = r.more || 0;
  // the folders of the other runs in the graphs: only those runs are asked for, and finished ones rarely
  const others = {};
  for (const id of L.picked) { const x = L.runs[id]; if (x && x.dir !== dir) (others[x.dir] = others[x.dir] || []).push(x); }
  for (const [xd, rs] of Object.entries(others)) {
    if (rs.every((x) => x.final || x.error) && Date.now() - feed(xd).t < 10000) continue;
    let rx;
    try { rx = await api.post("/api/live", { dir: xd, only: rs.map((x) => x.rid), offsets: feed(xd).offsets, sigs: feed(xd).sigs, slim: true }); } catch (e) { continue; }
    if (L.dir !== dir || L.gen !== gen) return;
    mergeLive(rx, xd);
  }
  L.more = more;
  if (more) setTimeout(() => pollLive().catch(() => {}), 0);  // a large folder comes in pieces: fetch the next one now
  for (const run of Object.values(L.runs)) {
    const jobs = feed(run.dir).jobs;
    run.job = jobOfRun(run, jobs);
    const jr = !!run.job && run.job.state === "running";
    // a run whose launch is known is running exactly while that launch runs; without a known launch (CLI runs)
    // recent writes are the only sign
    const recent = Date.now() / 1000 + (L.skew || 0) - run.tLast < 30;
    const st = run.error ? "error" : run.final ? (run.final.reached ? "reached" : "done") : jr || (!run.job && recent) ? "running" : "stopped";
    if (st !== run.status) { run.status = st; L.dirty = true; }
  }
  fillGraphs();
  const runningId = L.picked.find((id) => L.runs[id] && L.runs[id].status === "running");
  // follow the running run unless the user picked one; never stay on a finished run of an earlier launch
  const opt = $("#l-dir").selectedOptions[0];  // the folder was listed as "(starting…)": refresh its label now
  if (opt && /starting/.test(opt.textContent) && L.order.length && !L.dirsBusy) { L.dirsBusy = true; refreshDirs(true).finally(() => { L.dirsBusy = false; }); }
  if (!L.runs[L.focus] || !L.picked.includes(L.focus) || (!L.focusPinned && runningId && L.runs[L.focus].status !== "running")) L.focus = runningId || L.picked[0] || null;
  renderLive();
  renderNow();
}
/* What is in the graphs before the user chooses: all runs of an experiment that is running (they join as they start, up
   to MANY_RUNS), else the first run of the folder. Runs the user took out stay out. */
function fillGraphs() {
  const L = S.live, here = L.order.filter((id) => L.runs[id].dir === L.dir);
  L.picked = L.picked.filter((id) => L.runs[id]);
  if (!L.picked.length && !L.cleared && here.length) {
    if (L.jobs.some((j) => j.state === "running")) L.auto = L.dir;
    else if (L.auto !== L.dir) { L.picked.push(here[0]); L.dirty = true; }
  }
  if (L.auto === L.dir) for (const id of here) if (!L.picked.includes(id) && !L.dropped.has(id) && L.picked.length < MANY_RUNS) { L.picked.push(id); L.dirty = true; }
}
/* Once a second while something is written in the watched folders, every 5 s otherwise (a run started from a terminal
   still shows up by itself). */
function liveTick() {
  const L = S.live;
  if (!$("#view-live").classList.contains("active") || document.hidden) return;
  const busy = !L.dir || L.pollFail || dlaItems("running").length || L.order.some((id) => L.runs[id] && L.runs[id].status === "running")
    || [L.jobs, ...Object.values(L.feeds).map((f) => f.jobs)].some((js) => (js || []).some((j) => j.state === "running"));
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
  else if (ev.type === "dla") {  // computed after the run (hpcqc add-dla)
    const late = new Map(ev.steps.map((k, i) => [k, ev.dla[i]]));
    for (const s of run.steps) if (late.get(s.step)) s.dla = late.get(s.step);
  }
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
const expName = (d) => String(d || "").replace(/^results\//, "").replace(/^experiments\/([^/]+)\/results(\/|$)/, "$1/");
/* the method part of a run id "<experiment>-<problem>-<method[settings]>-<optimizer>-s<seed>" (no problem, no seed) */
function methodKey(r) { const g = runLabel(r).group, parts = g.split("-"); return parts.length >= 3 ? parts.slice(1).join("-") : g; }

/* One colour per run; one per method when the graphs hold more runs than a reader can tell apart. */
const MANY_RUNS = 12;
const colorMode = () => (S.live.picked.length > MANY_RUNS ? "group" : "run");
function colorKey(r, id) { const m = colorMode(); return m === "run" ? id : methodKey(r); }
/* Delete runs: their files move to results/_deleted, like a deleted experiment. */
async function deleteRuns(ids) {
  const L = S.live, runs = ids.map((id) => L.runs[id]).filter(Boolean);
  if (!runs.length) return;
  const names = runs.slice(0, 8).map((r) => { const lb = runLabel(r); return `• ${lb.m} on ${lb.p}${lb.seed !== undefined ? ` (seed ${lb.seed})` : ""}`; }).join("\n");
  if (!confirm(`Delete ${runs.length === 1 ? "this run" : `these ${runs.length} runs`}?\n${names}${runs.length > 8 ? `\n… and ${runs.length - 8} more` : ""}\n\nThe files move to results/_deleted, so you can still get them back.`)) return;
  const byDir = {};
  runs.forEach((r) => { (byDir[r.dir] = byDir[r.dir] || []).push(r); });
  for (const [dir, rs] of Object.entries(byDir)) {
    let r;
    try { r = await api.post("/api/delete_runs", { dir, runs: rs.map((x) => x.rid) }); }
    catch (e) { toast("not deleted: " + e.message, true); continue; }
    const gone = new Set(r.deleted);
    for (const x of rs) if (gone.has(x.rid)) { L.picked = L.picked.filter((id) => id !== x.id); if (L.focus === x.id) { L.focus = null; L.focusPinned = false; L.step = null; } forgetRun(x.id); }
    toast(r.kept.length ? `${gone.size} deleted; ${r.kept.length} still running, not deleted` : `${gone.size} run${gone.size === 1 ? "" : "s"} moved to ${r.moved_to}`, r.kept.length > 0);
  }
  if (!L.focus) L.focus = L.picked[0] || null;
  if (!L.picked.length) L.cleared = true;
  L.dirty = true; renderLive(); renderNow(); refreshDirs(true);
}
/* By run: every ticked run gets a colour of its own and keeps it while others come and go; after the
   palette is used up the colours repeat with a dashed, then a dotted line. */
function colors(shown) {
  const L = S.live, pal = PALETTE[theme()], keys = [], map = {};
  if (colorMode() === "run") {
    const on = new Set(shown), out = {}, dash = {};
    for (const id of Object.keys(L.slots)) if (!on.has(id)) delete L.slots[id];
    for (const id of shown) if (!(id in L.slots)) { const used = new Set(Object.values(L.slots)); let k = 0; while (used.has(k)) k++; L.slots[id] = k; }
    for (const id of L.order) {
      const k = L.slots[id];
      out[id] = k === undefined ? OTHER[theme()] : pal[k % pal.length];
      if (k >= pal.length) dash[id] = k < 2 * pal.length ? "7 4" : "2 3";
      if (k !== undefined) map[id] = out[id];
    }
    return { out, map, dash };
  }
  for (const id of L.picked) {
    const k = colorKey(L.runs[id], id);
    if (!(k in map)) { map[k] = keys.length < pal.length ? pal[keys.length] : OTHER[theme()]; keys.push(k); }
  }
  const out = {};
  for (const id of L.picked) out[id] = map[colorKey(L.runs[id], id)];
  return { out, map, dash: {} };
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
  const runs = L.picked.map((id) => L.runs[id]).filter(Boolean);  // in the graphs
  const here = L.order.map((id) => L.runs[id]).filter((r) => r.dir === L.dir);  // in the folder
  $("#l-runcount").textContent = L.more ? `loading ${here.length} of ${here.length + L.more}…` : here.length ? `${here.length} · ${here.filter((r) => r.status === "running").length} running` : "";
  if (!L.dir) { $("#l-runs").innerHTML = `<div class="empty">Choose a result folder above, or start a run from Configure.</div>`; }
  if (!L.dirty) return;
  L.dirty = false;
  // metric options
  const keys = new Set(["auto", "E", "err"]);
  runs.forEach((r) => { const s = r.steps[r.steps.length - 1]; if (s) Object.keys(s.metrics || {}).forEach((k) => keys.add(k)); });
  const cur = L.metric;
  $("#l-metric").innerHTML = [...keys].map((k) => `<option value="${k}" ${k === cur ? "selected" : ""}>${k === "auto" ? "automatic" : k === "err" ? QNAME["|err|"] : QNAME[k] || k}</option>`).join("");
  const mode = colorMode();
  const { out: col, dash } = colors(runs.map((r) => r.id));
  // the folder's runs: + puts one into the graphs, a click also makes it the active run
  const picked = new Set(L.picked), stTxt = (r) => ({ running: "running", done: "done", reached: "✓ target", error: "error", stopped: "stopped" }[r.status] || "");
  $("#l-runs").innerHTML = here.map((r) => {
    const lb = runLabel(r), last = r.steps[r.steps.length - 1], on = picked.has(r.id);
    const q = last ? qualityOf(r, last) : null;
    return `<div class="run-row ${L.focus === r.id ? "focus" : ""}" data-r="${esc(r.id)}">
      <button class="run-add ${on ? "on" : ""}" data-add="${esc(r.id)}" ${on ? `style="background:${col[r.id] || "var(--ink-3)"}"` : ""} title="${on ? "in the graphs: click to take it out" : "add to the graphs"}" aria-label="${on ? "remove from" : "add to"} the graphs">${on ? "✓" : "+"}</button>
      <span class="t1" title="${esc(r.rid)}">${esc(lb.m)}${lb.pool ? ` <span class="faint">${esc(lb.pool)}</span>` : ""}</span>
      <span class="st ${r.status}">${r.status === "running" ? `<span class="pulse" style="display:inline-block;margin-right:4px"></span>` : ""}${stTxt(r)}</span>
      <span class="t2"><span>${esc(lb.p)}${lb.seed !== undefined ? ` · s${lb.seed}` : ""}</span><span>k=${last ? last.step : 0}</span>${q && q.v !== null ? `<span>${q.key} ${fmt(q.v)}</span>` : ""}</span>
      </div>`;
  }).join("") || (L.dir ? `<div class="empty">no runs in this folder yet…</div>` : $("#l-runs").innerHTML);
  $$("#l-runs .run-row").forEach((e) => e.onclick = (ev) => {
    const id = e.dataset.r;
    if (ev.target.closest("[data-add]")) { if (picked.has(id)) unpickRun(id); else pickRuns([id]); }
    else pickRuns([id], true);
  });
  const dirsIn = new Set(runs.map((r) => r.dir)).size;
  const name = (r) => { const lb = runLabel(r); return `${dirsIn > 1 ? lb.exp + ": " : ""}${lb.m}${lb.pool ? " " + lb.pool : ""} · ${lb.p}${lb.seed !== undefined ? " s" + lb.seed : ""}`; };
  // the container: one chip per run in the graphs; its colour is the key of the charts
  const visKeys = new Set(runs.map((r) => colorKey(r, r.id)));
  const methodOf = (k) => methodKey(rep[k]);
  const rep = {};  // one run per colour: "method · pool"; the full settings only where two colours would read the same
  runs.forEach((r) => { const k = colorKey(r, r.id); if (!(k in rep)) rep[k] = r; });
  const short = (k) => { const lb = runLabel(rep[k]); return lb.m + (lb.pool ? " · " + lb.pool : ""); };
  const same = {};  // short label -> the colour keys that share it
  visKeys.forEach((k) => { (same[short(k)] = same[short(k)] || []).push(k); });
  const toks = (id) => { const k = methodOf(id); return ((k.match(/\[([^\]]*)\]/) || [])[1] || "").split("_").filter(Boolean).concat(k.endsWith("-bfgs") ? [] : [k.split("-").pop()]); };
  const mlabel = (k) => {  // "qaoa_layerwise (seed1)": only the settings in which it differs from the others
    const ks = same[short(k)];
    if (ks.length < 2) return short(k);
    const common = toks(ks[0]).filter((t) => ks.every((x) => toks(x).includes(t)));
    const own = toks(k).filter((t) => !common.includes(t));
    return own.length ? `${short(k)} (${own.join(" ")})` : short(k);
  };
  $("#l-pickcount").textContent = runs.length ? `${runs.length} run${runs.length === 1 ? "" : "s"}${dirsIn > 1 ? ` from ${dirsIn} experiments` : ""} · click one to see its details below` : "";
  $("#l-clear").classList.toggle("hidden", !runs.length);
  const lack = runs.filter(lacksDla).length;
  $("#l-dla").classList.toggle("hidden", !lack);
  $("#l-dla").textContent = `Run dim(DLA) (${lack} run${lack === 1 ? "" : "s"})`;
  $("#l-picked").innerHTML = runs.map((r) => {
    const lb = runLabel(r), kk = colorKey(r, r.id), set = same[short(kk)] && same[short(kk)].length > 1 ? (mlabel(kk).match(/\((.*)\)$/) || [])[1] : "";
    return `<div class="pick ${L.focus === r.id ? "active" : ""}" data-p="${esc(r.id)}" title="${esc(r.rid)}">
      <i class="${dash[r.id] ? "dashed" : ""}" style="--c:${col[r.id] || "var(--ink-3)"}"></i>
      <span class="pk"><b>${esc(lb.m)}</b>${set ? ` <span class="faint">${esc(set)}</span>` : ""} · ${esc(lb.p)}${lb.seed !== undefined ? ` s${lb.seed}` : ""}<span class="pd">${esc(lb.exp)}${r.status === "running" ? " · running" : ""}</span></span>
      <button data-x="${esc(r.id)}" title="remove from the graphs" aria-label="remove from the graphs">−</button></div>`;
  }).join("") || `<div class="hint">Nothing in the graphs yet. Press <b>+</b> next to a run below; you can add runs from several folders.</div>`;
  $$("#l-picked .pick").forEach((e) => e.onclick = (ev) => {
    if (ev.target.dataset.x) { unpickRun(ev.target.dataset.x); return; }
    activateRun(e.dataset.p); L.dirty = true; renderLive(); renderNow();
  });
  // charts
  const vis = runs;
  const focus = L.focus;
  const sty = (r) => ({ width: r.id === focus ? 2.6 : 1.7, opacity: !focus || r.id === focus || vis.length < 2 ? 1 : mode === "run" ? 0.85 : 0.5, ...(dash[r.id] ? { dash: dash[r.id] } : {}) });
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
  // a fixed circuit (static method: one step) is a baseline: a level line over the steps of the growing methods
  const fixed = (r) => r.final && /optimised$/.test(String(r.final.stop_reason || "")) && r.steps.length && r.steps[r.steps.length - 1].step <= 1;
  const xEnd = Math.max(1, ...vis.filter((r) => !fixed(r)).map((r) => (r.steps.length ? r.steps[r.steps.length - 1].step : 0)));
  const level = (series) => series.map((x) => {
    const r = L.runs[x.run], last = x.pts[x.pts.length - 1];
    if (!r || !fixed(r) || !last) return x;
    const note = `fixed circuit (${String(r.final.stop_reason).replace(" optimised", "")}): one optimisation, drawn as a level line`;
    return Object.assign(x, { pts: Array.from({ length: xEnd + 1 }, (_, k) => [k, last[1], { note }]), dash: "2 5", markLast: false, bands: [], marks: [], name: x.name + " (fixed)" });
  });
  // optimizer: iterations per step; ✕ where it did not end cleanly (SciPy message)
  const optIt = (s) => (s.opt ? (s.opt.nit ?? s.opt.steps ?? null) : null);
  const optBad = (s) => s.opt && /maximum number|limit|precision loss|not necessarily achieved|abnormal/i.test(String(s.opt.message || ""));
  const oser = ser((s) => [s.step, optIt(s), optBad(s) ? { note: String(s.opt.message) } : s.opt && s.opt.method === "qngd" ? { note: "natural-gradient updates (fixed number)" } : undefined])
    .map((x) => Object.assign(x, { marks: L.runs[x.run].steps.map((s, i) => (optBad(s) ? { i, kind: "x" } : null)).filter(Boolean) }));
  S.charts.opt.update(oser, { empty: "no optimizer in these runs (feedback methods set their angles by a rule)" });
  const PL = {};  // run id -> plateaus (bands, marks, a note per step)
  if ($("#l-plateau").checked) vis.forEach((r) => { PL[r.id] = plateaus(r); });
  const mark = (series, fx) => series.map((x) => { const p = PL[x.run]; if (!p) return x; x.pts = x.pts.map((q, i) => (p.note[i] ? [q[0], q[1], { ...(q[2] || {}), note: p.note[i] }] : q)); return Object.assign(x, { bands: vis.length <= 2 || x.run === focus ? p.bands : [], marks: p.marks }); });  // bands of many runs would blur: only the clicked one
  S.charts.q_step.update(level(mark(ser((s, r) => [s.step, qualityOf(r, s).v]))), { logY: logQ, refs: qrefs, yLabel: ylab });
  S.charts.q_budget.update(mark(ser((s, r) => [s.budget, qualityOf(r, s).v])), { logY: logQ, refs: qrefs });
  S.charts.q_cnots.update(ser((s, r) => [s.cnots ?? null, qualityOf(r, s).v]).map((x) => Object.assign(x, { pts: x.pts.filter((p) => p[0] !== null) })), { logY: logQ, refs: qrefs, empty: "no CNOT count logged" });
  const e0 = {};
  vis.forEach((r) => { const p = r.header && r.header.problem; if (p && p.E0 !== null && p.E0 !== undefined) e0[p.name] = p.E0; });
  S.charts.E.update(level(mark(ser((s) => [s.step, s.E]))), { refs: Object.entries(e0).map(([n, y]) => ({ y, label: Object.keys(e0).length > 1 ? `E₀ ${n}` : "E₀" })) });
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
  S.charts.dla.update(dser, { logY: dmax / Math.max(dmin, 1) > 200, empty: "no dim(DLA) in these runs: press “Run dim(DLA)” above" });
  S.charts.rank.update([...ser((s) => [s.step, s.metric_rank]), ...ser((s) => [s.step, s.n_params], { dash: "5 4", width: 1.3, noHover: false })].map((s, i) => i >= vis.length ? Object.assign(s, { name: s.name + " (params)" }) : s), { empty: "no metric rank logged" });
  S.charts.cnots.update(ser((s) => [s.step, s.cnots]), { empty: "no CNOT count logged" });
  renderFocus();
}
/* Flat stretches of a run, from logged numbers only (no extra computation):
     conv  = dH / dH0, the energy spread compared with the start: 0 exactly at an eigenstate (a solution);
     share = how much of the largest possible slope the best operator still sees (FINDINGS 3.12; gs in the step);
   converged: conv < 1 %, not marked;  stuck: share < 1 % while conv >= 1 % (the same limits as the relative stop
   rule), ◆ where it starts;  "start": already stuck at the first ranking (barren-plateau-like), ■;  flat: the energy
   gained over the last 3 steps is below 1 % of the gain so far, light band. Selection at step k is measured at the
   state of step k-1, so its verdict belongs to that point. */
const PLATEAU = { conv: 0.01, rel: 1e-3, share: 0.01, gain: 1e-2, span: 3 };
function plateaus(r) {
  const st = r.steps, n = st.length, note = new Array(n).fill(""), kind = new Array(n).fill(null);
  const dH0 = (st.find((s) => s.dH > 0) || {}).dH;
  const share = (s) => (s.gs !== undefined ? s.gs : s.selection && s.selection.max_grad !== undefined && s.selection.dH ? Math.min(1, Math.abs(s.selection.max_rel ?? s.selection.max_grad / (2 * s.selection.dH))) : null);
  const E0 = r.header && r.header.problem ? r.header.problem.E0 : null, span0 = E0 !== null && E0 !== undefined && n ? st[0].E - E0 : 0;
  // older runs have no dH: then "converged" = within 0.1 % of the way from the start to the exact energy
  const far = (s) => (dH0 && s.dH !== undefined && s.dH !== null ? s.dH / dH0 >= PLATEAU.conv : span0 > 0 ? (s.E - E0) / span0 >= PLATEAU.rel : true);
  const pct = (x) => (x < 0.001 ? x.toExponential(0) : (100 * x).toPrecision(2) + " %");
  for (let i = 0; i < n; i++) {
    const s = st[i], g = st[i + 1] ? share(st[i + 1]) : null;
    if (!far(s)) continue;
    // stuck needs two rankings in a row: after one, a new cost layer can still open a direction (FINDINGS 3.10)
    const low = (k) => k >= 0 && k + 1 < n && far(st[k]) && share(st[k + 1]) !== null && share(st[k + 1]) < PLATEAU.share;
    if (g !== null && g < PLATEAU.share && (low(i - 1) || low(i + 1) || (i === 0 && !st[1 + 1]))) {
      kind[i] = i === 0 ? "start" : "stuck";
      note[i] = `${i === 0 ? "stuck from the start (barren-plateau-like)" : "stuck"}: the best operator sees ${pct(g)} of the possible slope, energy spread ${dH0 ? pct(s.dH / dH0) : "?"} of the start`;
      continue;
    }
    const j = st.findIndex((x) => x.step >= s.step - PLATEAU.span);
    const gain = st[0].E - s.E, recent = st[j].E - s.E;
    if (i >= PLATEAU.span && j < i && gain > 0 && recent < PLATEAU.gain * gain) {
      kind[i] = "flat";
      note[i] = `flat: ${recent.toExponential(1)} gained over the last ${s.step - st[j].step} steps`;
    }
  }
  const bands = [], marks = [];
  let end = -1;
  for (let i = 0; i < n; i++) {
    if (!kind[i]) continue;
    const strong = kind[i] !== "flat";
    let k = i;
    while (k + 1 < n && kind[k + 1] && (kind[k + 1] !== "flat") === strong) k++;
    bands.push([Math.max(0, end + 1, i - (strong ? 0 : PLATEAU.span)), k, strong]);
    end = k;
    if (strong && kind[i - 1] !== "stuck" && kind[i - 1] !== "start") marks.push({ i, kind: kind[i] });
    i = k;
  }
  return { bands, marks, note };
}
function renderJobPill() {
  const L = S.live, j = (L.jobs || []).slice(-1)[0];
  if (!j || j.state === "done") { $("#l-job").innerHTML = ""; return; }
  const cls = j.state === "running" ? "run" : j.state === "failed" ? "fail" : "";
  $("#l-job").innerHTML = `<span class="pill ${cls}">${j.state === "running" ? `<span class="pulse"></span>` : ""}${j.state} · ${fmtT(j.elapsed_s)}</span>
    ${j.state === "running" ? `<button class="btn sm danger" id="l-stop">Stop</button>` : `<button class="btn sm" id="l-rerun" data-tip="Start this experiment again from its saved config (${esc(j.config)}), into the same folder. Runs that already finished are kept and skipped (resume); unfinished runs start from the beginning.">Run again</button>`}<button class="btn sm ghost" id="l-log">log</button>`;
  if ($("#l-stop")) $("#l-stop").onclick = async () => { if (confirm("Stop this experiment (all its runs)?")) { try { await api.post("/api/stop", { id: j.id }); toast("stopping…"); pollLive().then(pollJobs).catch(() => {}); } catch (e) { toast("could not reach the GUI server to stop it: " + e.message, true); } } };
  if ($("#l-rerun")) $("#l-rerun").onclick = async () => {
    if (!confirm(`Run ${j.config} again into ${j.dir}? Finished runs are kept.`)) return;
    try {
      const c = await api.get(`/api/config?path=${encodeURIComponent(j.config)}`);
      const r = await api.post("/api/run", { yaml: c.yaml, resume: true });
      if (!r.ok) { toast((r.errors || ["could not start"]).join("; "), true); return; }
      if (r.queued) { queued(r); return; }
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
  if (!r) $("#i-title").textContent = $("#t-sub").textContent = $("#c-sub").textContent = "";
  if (!r) { $("#pv-body").innerHTML = `<div class="empty">Click a run in “In the graphs”.</div>`; $("#pv-sub").textContent = ""; }
  if (!r) { $("#l-kpis").innerHTML = ""; $("#i-body").innerHTML = `<div class="empty">Select a run.</div>`; $("#t-body").innerHTML = `<div class="empty">The method explains every step here.</div>`; $("#c-body").innerHTML = ""; return; }
  const n = r.steps.length;
  const follow = $("#i-follow").checked || L.step === null;
  const idx = follow ? n - 1 : Math.max(0, Math.min(n - 1, r.steps.findIndex((s) => s.step === L.step)));
  const s = r.steps[idx];
  const lb = runLabel(r);
  $("#i-title").textContent = $("#t-sub").textContent = `${lb.m} · ${lb.p}`;
  // problem picture for the selected step (state view from the live file)
  const sv = s ? r.views[s.step] : null;
  $("#pv-body").innerHTML = window.drawProblem(r.view0, sv);
  $("#pv-sub").textContent = s ? `${lb.m} · ${lb.p} · step ${s.step}${sv ? "" : r.view0 ? " (no snapshot for this step)" : ""}` : lb.p;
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
    const last = r.steps.length && s === r.steps[r.steps.length - 1], nz = s.noise || (last && f && f.noise);
    if (nz) {
      const nq = nz.metrics && (nz.metrics.r !== undefined ? ["r", nz.metrics.r] : nz.metrics.err !== undefined ? ["error", nz.metrics.err] : ["energy", nz.metrics.E]);
      kp.push(nz.skipped ? ["with noise", "–", nz.skipped] : [`${nq[0]} with noise`, fmt(nq[1]), nz.valid !== undefined ? `${(100 * nz.valid).toFixed(0)} % of the results are tours` : `no gate error in ${(100 * nz.p_no_gate_error).toFixed(0)} % of the runs`]);
    }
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
      o ? ["optimiser", o.method === "qngd" ? `${o.steps} natural-gradient steps, size ${o.eta}` : `${o.nit ?? "–"} it · ${o.nfev ?? "–"} E · ${o.njev ?? "–"} grad · ${o.units ?? "–"} units`] : null,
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
  const intro = (r.intro || []).map((sec) => sec.level === 0 ? `<h4>${mathHtml(sec.h)}</h4>${sec.p.map((p) => `<p class="faint">${mathHtml(p)}</p>`).join("")}` : sec.level === 1 ? `<h4>${mathHtml(sec.h)}</h4>${sec.p.map((p) => `<p>${mathHtml(p)}</p>`).join("")}` : `<h5>${mathHtml(sec.h)}</h5>${sec.p.map((p) => `<p>${mathHtml(p)}</p>`).join("")}`).join("");
  const steps = r.steps.filter((x) => x.step > 0).map((x) => {
    const ps = r.narr[x.step] || [];
    return `<div class="stp ${s && x.step === s.step ? "cur" : ""}" data-k="${x.step}"><div class="t">Step ${x.step}${x.chosen && x.chosen.length ? " · +" + esc(x.chosen.join(" + ")) : ""}</div>${ps.map((p) => `<p class="${/TARGET REACHED/.test(p) ? "reached" : ""}">${mathHtml(p)}</p>`).join("") || `<p class="faint">E = ${fmt(x.E)}</p>`}</div>`;
  }).join("");
  const stop = r.final ? `<div class="stop"><b>Finished.</b> ${mathHtml(r.stopText || r.final.stop_reason || "")}</div>` : r.error ? `<div class="alert bad"><b>The run failed.</b><pre class="code" style="max-height:200px">${esc(r.error.slice(-1500))}</pre></div>` : "";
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
  $("#c-body").innerHTML = ops.map((o) => `<span class="op ${o.cost ? "cost" : ""} ${s && o.k === s.step ? "cur" : ""} ${removed.has(o.name) && !o.cost ? "removed" : ""}" data-k="${o.k}" title="added at step ${o.k}">${o.cost ? mathHtml(o.name) : esc(o.name)}</span>`).join("") || `<span class="hint">The operators appear here as they are added.</span>`;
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
  const runs = L.order.map((id) => L.runs[id]).filter((x) => x.dir === L.dir);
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
        if (window.PHASE_TEXT && PHASE_TEXT[ph.phase]) body += `<div class="hint now-expl">${mathHtml(PHASE_TEXT[ph.phase])}</div>`;
        if (health !== "good" && last) {
          const durs = r.steps.slice(1).map((x, i) => x.wall_s - r.steps[i].wall_s).filter((x) => x > 0);
          if (durs.length) body += `<div class="hint">For comparison: earlier steps took ${fmtT(Math.min(...durs))}–${fmtT(Math.max(...durs))} each.</div>`;
        }
      } else body += `<div class="hint">Waiting for the run's first progress report…</div>`;
    } else if (r.final) {
      body += `<div class="now-final">${mathHtml(r.stopText || r.final.stop_reason || "")}</div>`;
      const w = whyShort(r);
      if (w && !/Stopped: p_max/.test(r.stopText || "")) body += `<div class="hint now-expl">${esc(w)}</div>`;
    } else if (r.error) body += `<div class="now-final bad">The run failed; the error is in the narration panel.</div>`;
    else if (r.status === "stopped") body += `<div class="hint now-why-stopped">${esc(whyStopped(r))}</div>`;
  }
  el.innerHTML = body || `<div class="empty">${L.dir ? "Click a run in the list, or press + to put it into the graphs." : "Choose a result folder above, or start an experiment from “New experiment”."}</div>`;
}

function deviceBadge(r) {
  const used = r.header && r.header.backend && r.header.backend.device_used;
  if (r.header && r.header.backend && r.header.backend.engine === "pennylane") return ` <span class="badge" data-tip="PennyLane computed every state, energy and slope of this run (${esc(r.header.backend.device || "")})">in PennyLane</span>`;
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

/* ---------------------------------------------------------------- collapsible cards (the run lists, the graphs box and the detail panels) */
function initCollapsibles() {
  const saved = JSON.parse(localStorage.getItem("hpcqc-collapsed") || "{}");
  $$("[data-collapse]").forEach((b) => {
    const card = document.getElementById(b.dataset.collapse), h = $(".hd h2", card);
    const apply = (on) => {
      card.classList.toggle("collapsed", on);
      b.textContent = on ? "▸" : "▾"; b.title = on ? "show" : "hide"; b.setAttribute("aria-expanded", String(!on));
      if (card.id === "l-runs-card") card.closest(".live-grid").classList.toggle("runs-off", on);  // the charts take the room
      if (card.id === "e-list-card") card.closest(".e-grid").classList.toggle("list-off", on);  // the README takes the room
    };
    const toggle = () => { const on = !card.classList.contains("collapsed"); saved[card.id] = on; localStorage.setItem("hpcqc-collapsed", JSON.stringify(saved)); apply(on); };
    apply(!!saved[card.id]);
    b.onclick = (e) => { e.stopPropagation(); toggle(); };
    h.onclick = toggle; h.classList.add("clickable");
  });
}

/* ================================================================== RESULTS */
async function deleteExperiment(dir, n) {
  if (!confirm(`Delete the experiment "${expName(dir)}" (${n} run${n === 1 ? "" : "s"})?\n\nThe folder is moved to ${dir.replace(/(^|\/)results\/.*$/, "$1results")}/_deleted/; you can restore it from there, or empty that folder to free the space.`)) return;
  try { const r = await api.post("/api/delete_experiment", { dir }); toast(`moved to ${r.moved_to}`); }
  catch (e) { toast("delete: " + e.message, true); return; }
  S.results.sel.delete(dir);
  S.results.dirs = S.results.dirs.filter((d) => d.dir !== dir);
  $("#r-sel").textContent = S.results.sel.size ? `${S.results.sel.size} selected` : "";
  for (const id of Object.keys(S.live.runs)) if (S.live.runs[id].dir === dir) { S.live.picked = S.live.picked.filter((x) => x !== id); forgetRun(id); }
  if (!S.live.runs[S.live.focus]) S.live.focus = S.live.picked[0] || null;
  if (S.live.dir === dir) S.live.dir = "";
  S.live.dirty = true;
  S.results.dirsKey = null;
  renderDirList(); refreshDirs(true);
  if (window.refreshExploreDirs) { window.forgetExploreDir(dir); window.refreshExploreDirs(true); }
}
function initResults() {
  $("#r-by").innerHTML = ["problem", "method", "pool", "seed", "optimizer"].map((b) => `<span class="chip ${S.results.by.includes(b) ? "on" : ""}" data-b="${b}">${b}</span>`).join("");
  $$("#r-by .chip").forEach((c) => c.onclick = () => { const b = c.dataset.b, by = S.results.by; by.includes(b) ? by.splice(by.indexOf(b), 1) : by.push(b); c.classList.toggle("on"); autoCompare(); });
  $("#r-where").addEventListener("keydown", (e) => { if (e.key === "Enter") compareResults(); });
  $("#r-search").oninput = renderDirList;
  $("#r-go").onclick = compareResults;
  $("#r-figs").onclick = makeFigures;
}
function renderDirList() {
  const q = ($("#r-search").value || "").toLowerCase();
  const ds = S.results.dirs.filter((d) => !q || d.dir.toLowerCase().includes(q));
  $("#r-dirs").innerHTML = ds.map((d) => `<label class="dir"><input type="checkbox" data-d="${esc(d.dir)}" ${S.results.sel.has(d.dir) ? "checked" : ""}><span class="p" title="${esc(d.dir)}">${d.running ? "● " : ""}${esc(expName(d.dir))}</span><span class="faint">${Math.max(d.runs, d.live)}</span></label>`).join("") || `<div class="empty">no result folders</div>`;
  $$("#r-dirs .dir").forEach((row) => row.oncontextmenu = (e) => { e.stopPropagation(); folderMenu(e, $("input", row).dataset.d); });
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
  if (v === "experiments") window.renderExperiments?.();
  if (v === "explore") { window.refreshExploreDirs?.().then(() => window.refreshExploreDirs(true)); window.renderExplore?.(); }
}
async function pollJobs() {
  try { S.jobsAll = await api.get("/api/jobs"); } catch (e) { return; }
  $("#live-dot").classList.toggle("hidden", !S.jobsAll.some((j) => j.state === "running"));
  await pollDla();
}
async function main() {
  const saved = localStorage.getItem("hpcqc-theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  document.documentElement.dataset.theme = saved;
  $("#theme").onclick = () => { const t = theme() === "dark" ? "light" : "dark"; document.documentElement.dataset.theme = t; localStorage.setItem("hpcqc-theme", t); S.live.dirty = true; renderLive(); renderMachine(); };
  $$("nav.tabs button").forEach((b) => b.onclick = () => switchView(b.dataset.view));
  window.addEventListener("hashchange", () => { const v = location.hash.slice(1); if (["configure", "experiments", "live", "results", "explore"].includes(v)) switchView(v); });
  $("#drawer-close").onclick = closeDrawer; $("#drawer-bg").onclick = closeDrawer;
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeDrawer(); });
  $("#meters").onclick = () => { openDrawer("Machine", "", "machine"); renderMachineDrawer(); };
  initLive(); initResults(); initCollapsibles();
  const tab = location.hash.slice(1);
  if (["experiments", "live", "results", "explore"].includes(tab)) switchView(tab);  // show the tab of the address at once, fill it after
  refreshDirs();
  const linked = new URLSearchParams(location.search).get("dir");  // deep link: ?dir=<result folder> opens it in Live
  if (linked) openLive(linked);
  const cmp = new URLSearchParams(location.search).get("cmp");  // ?dir=A&cmp=B,C overlays B and C on A
  if (linked && cmp) for (const d of cmp.split(",").filter(Boolean)) await addFolder(d);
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
