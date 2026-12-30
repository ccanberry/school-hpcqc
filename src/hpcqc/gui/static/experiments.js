/* hpcqc gui, page "Experiments": shows the experiments folder (README and configs of each experiment) and runs it.
 * Files and folders are made, renamed and deleted in the file browser, never here; the page reads them again whenever
 * it is opened or gets the focus. Data: GET /api/folders and /api/experiment?name=... (server.py: experiment_page). */
"use strict";
(function () {
  const $ = (s, el = document) => el.querySelector(s), $$ = (s, el = document) => [...el.querySelectorAll(s)];
  const E = { name: localStorage.getItem("hpcqc-experiment") || "", root: null, seen: "", call: 0 };

  /* a small Markdown reader: headings, tables, lists, code, quotes, bold, italic, links, pictures */
  function inline(s, base) {
    const keep = [], put = (h) => `\u0000${keep.push(h) - 1}\u0000`, url = (u) => (/^(https?:|\/)/.test(u) ? u : `/files/${base}/${u}`);
    s = s.replace(/`([^`]+)`/g, (_, c) => put(`<code>${esc(c)}</code>`));
    s = esc(s)
      .replace(/!\[([^\]]*)\]\(([^)]+)\)/g, (_, a, u) => put(`<img src="${esc(url(u))}" alt="${a}">`))
      .replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, t, u) => put(/^https?:/.test(u) ? `<a href="${u}" target="_blank" rel="noopener">${t}</a>` : `<a href="#" data-file="${u}">${t}</a>`))
      .replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/(^|[^\w*])\*([^*\s][^*]*?)\*(?!\w)/g, "$1<i>$2</i>");
    return s.replace(/\u0000(\d+)\u0000/g, (_, k) => keep[k]).replace(/\u0000(\d+)\u0000/g, (_, k) => keep[k]);
  }
  function markdown(text, base) {
    const L = text.replace(/<!--[\s\S]*?-->/g, "").split("\n"), out = [], cells = (l) => l.trim().replace(/^\||\|$/g, "").split("|").map((c) => inline(c.trim(), base));
    let i = 0;
    while (i < L.length) {
      const l = L[i];
      let m;
      if (/^```/.test(l)) { const c = []; for (i++; i < L.length && !/^```/.test(L[i]); i++) c.push(L[i]); i++; out.push(`<pre class="code">${esc(c.join("\n"))}</pre>`); }
      else if ((m = l.match(/^(#{1,5})\s+(.*)/))) { out.push(`<h${m[1].length}>${inline(m[2], base)}</h${m[1].length}>`); i++; }
      else if (/^\s*\|/.test(l) && /^\s*\|[\s:|-]+$/.test(L[i + 1] || "")) {
        const rows = [`<tr>${cells(l).map((c) => `<th>${c}</th>`).join("")}</tr>`];
        for (i += 2; i < L.length && /^\s*\|/.test(L[i]); i++) rows.push(`<tr>${cells(L[i]).map((c) => `<td>${c}</td>`).join("")}</tr>`);
        out.push(`<div class="tbl-wrap"><table class="tbl">${rows.join("")}</table></div>`);
      } else if ((m = l.match(/^\s*([-*]|\d+\.)\s+/))) {
        const tag = /\d/.test(m[1]) ? "ol" : "ul", items = [];
        for (; i < L.length && L[i].trim(); i++) { const x = L[i].match(/^\s*(?:[-*]|\d+\.)\s+(.*)/); if (x) items.push(x[1]); else if (items.length) items[items.length - 1] += " " + L[i].trim(); }
        out.push(`<${tag}>${items.map((x) => `<li>${inline(x, base)}</li>`).join("")}</${tag}>`);
      } else if (/^>\s?/.test(l)) { const c = []; for (; i < L.length && /^>\s?/.test(L[i]); i++) c.push(L[i].replace(/^>\s?/, "")); out.push(`<blockquote>${inline(c.join(" "), base)}</blockquote>`); }
      else if (!l.trim()) i++;
      else { const c = []; for (; i < L.length && L[i].trim() && !/^(#{1,5}\s|```|\s*\||>\s?|\s*[-*]\s|\s*\d+\.\s)/.test(L[i]); i++) c.push(L[i]); if (!c.length) c.push(L[i++]); out.push(`<p>${inline(c.join(" "), base)}</p>`); }
    }
    return out.join("\n");
  }
  window.renderMarkdown = markdown;

  function row(c, k) {
    if (c.error) return `<div class="e-row"><div><b class="mono">${esc(c.file)}</b><div class="alert bad">${esc(c.error)}</div></div></div>`;
    const all = c.done >= c.total, st = c.running ? `<span class="badge t-general"><span class="pulse"></span> running</span>` : all ? `<span class="badge good">done</span>` : c.done ? `<span class="badge warn">${c.done} of ${c.total}</span>` : `<span class="badge">not run</span>`;
    return `<div class="e-row"><div><b class="mono">${esc(c.file.replace(/\.yaml$/, ""))}</b> ${st} <span class="faint">${c.total} run${c.total === 1 ? "" : "s"}</span><div class="hint">${esc(c.description || "")}</div></div>
      <div class="e-btns"><button class="btn sm" data-a="load" data-k="${k}" title="fill steps 1 to 4 from this file, to look at it or to change it">look at it</button>${c.done ? `<button class="btn sm" data-a="show" data-k="${k}">results</button>` : ""}<button class="btn sm primary" data-a="run" data-k="${k}" ${c.running ? "disabled" : ""}>${c.running ? "running" : all ? "run again…" : c.done ? "run the rest" : "run"}</button></div></div>`;
  }
  async function act(a, c) {
    try {
      if (a === "show") return openLive(c.dir);
      if (a === "load") { switchView("configure"); await renderConfigList(); $("#y-load").value = c.path; return loadConfigFile(); }
      const all = c.done >= c.total;
      if (all && !confirm(`Run all ${c.total} runs of ${c.file} again?\n\nThe results of now move to the folder _deleted next to them, so you can still get them back.`)) return;
      const r = c.done ? await api.post("/api/run_again", { dir: c.dir, fresh: all })
        : await api.post("/api/run", { yaml: (await api.get(`/api/config?path=${encodeURIComponent(c.path)}`)).yaml, jobs: +$("#c-jobs").value || 1, force: true });
      if (r.ok === false) return toast((r.errors || ["not started"]).join("\n"), true);
      if (r.queued) return queued(r);
      toast(`started: ${c.file}`); await refreshDirs(); openLive(c.dir, true);
    } catch (e) { toast(e.message, true); }
  }
  function show(name, p) {
    $$("#e-list button").forEach((b) => b.classList.toggle("on", b.dataset.e === name));
    const f = E.root.folders.find((x) => x.name === name), n = p.configs.length, done = p.configs.filter((c) => !c.error && c.done >= c.total).length;
    $("#e-title").textContent = (f && f.title) || name;
    $("#e-count").textContent = n ? `${done} of ${n} config${n === 1 ? "" : "s"} done` : "";
    $("#e-open").classList.remove("hidden"); $("#e-open").onclick = () => openFolder(p.folder);
    $("#e-configs").innerHTML = p.configs.map(row).join("") || (/<!--\s*runs with scripts\s*-->/.test(p.readme)  // a line in the README says so (experiments with programs of others)
      ? `<div class="empty">This experiment runs with scripts, see the README below.</div>`
      : `<div class="empty">No configs yet. Put YAML files into the folder configs/ of this experiment, and they appear here.</div>`);
    $$("#e-configs button").forEach((b) => b.onclick = () => act(b.dataset.a, p.configs[+b.dataset.k]));
    $("#e-readme").innerHTML = markdown(p.readme, p.folder);
    links($("#e-readme"), p.folder);
  }
  function links(el, base) {
    $$("a[data-file]", el).forEach((a) => a.onclick = async (e) => {
      e.preventDefault();
      const r = await fetch(`/files/${base}/${a.dataset.file}`);
      if (!r.ok) return toast(`${a.dataset.file}: open it in the file browser`, true);
      const t = await r.text();
      openDrawer(a.dataset.file, /\.md$/.test(a.dataset.file) ? `<div class="md">${markdown(t, base)}</div>` : `<pre>${esc(t)}</pre>`);
    });
  }
  /* read the folder and draw it; nothing is drawn again if nothing changed (the reader keeps the place in the README) */
  window.renderExperiments = async function (name) {
    const call = ++E.call;  // only the newest call draws: an older, slower answer must not replace the choice
    if (name) { E.name = name; localStorage.setItem("hpcqc-experiment", name); }
    let r, p = null;
    try {
      r = await api.get("/api/folders");
      const n = r.folders.some((f) => f.name === E.name) ? E.name : (r.folders[0] || {}).name;
      if (n && n !== E.shown && call === E.call) wait(r, n);  // never an empty page while a large experiment is read
      if (n) p = await api.get(`/api/experiment?name=${encodeURIComponent(n)}`);
    } catch (e) { return call === E.call && toast(e.message, true); }
    if (call !== E.call) return;
    const seen = JSON.stringify([r, p]);
    if (seen === E.seen) return;
    E.seen = seen; E.shown = p ? p.name : "";
    list(r);
    if (p) return show(p.name, p);
    $("#e-title").textContent = "No experiment"; $("#e-count").textContent = ""; $("#e-open").classList.add("hidden");
    $("#e-configs").innerHTML = $("#e-readme").innerHTML = "";
  };
  function wait(r, n) {
    list(r); E.seen = E.shown = "";
    $$("#e-list button").forEach((b) => b.classList.toggle("on", b.dataset.e === n));
    $("#e-title").textContent = (r.folders.find((f) => f.name === n) || {}).title || n;
    $("#e-count").textContent = ""; $("#e-open").classList.add("hidden"); $("#e-readme").innerHTML = "";
    $("#e-configs").innerHTML = `<div class="empty">Reading the configs of this experiment… The first time this can take a minute.</div>`;
  }
  function list(r) {
    E.root = r;
    $("#e-root").classList.toggle("hidden", !r.exists); $("#e-root").onclick = () => openFolder("experiments");
    $("#e-where").innerHTML = `This page shows and runs what is in <code>${esc(r.root)}</code>. Add, rename and delete experiments in your file browser.`;
    $("#e-list").innerHTML = r.folders.map((f) => `<button data-e="${esc(f.name)}">${esc(f.title || f.name)}<span class="faint mono">${esc(f.name)}</span></button>`).join("")
      || `<div class="empty">No experiments yet. An experiment is a folder with a README.md and a folder configs/ with YAML files.</div>`;
    $$("#e-list button").forEach((b) => b.onclick = () => window.renderExperiments(b.dataset.e));
  }
  const active = () => $("#view-experiments").classList.contains("active");
  window.addEventListener("focus", () => { if (active()) window.renderExperiments(); });  // back from the file browser
  if (active()) window.renderExperiments();  // opened here: app.js switched before this script was there
})();
