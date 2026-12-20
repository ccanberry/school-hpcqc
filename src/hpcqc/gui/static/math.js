/* Plain-text formulas of the narration and the method pages as real ones: g_j, F^-1, exp(-i theta G_j), <psi|H|psi>.
 * mathHtml(text) escapes the text itself and returns HTML. Names of parameters and code (p_max, geo_eps, adapt_qaoa)
 * stay as they are: a formula symbol is one letter, or a Greek letter written out. */
(function () {
  const GREEK = { alpha: "α", beta: "β", gamma: "γ", delta: "δ", epsilon: "ε", eps: "ε", eta: "η", theta: "θ", kappa: "κ", lambda: "λ", mu: "μ", nu: "ν", rho: "ρ", sigma: "σ", tau: "τ", phi: "φ", chi: "χ", psi: "ψ", omega: "ω" };
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const minus = (s) => s.replace(/-/g, "−");
  const inner = (s) => s.replace(/^\{|\}$/g, "");
  const letter = (c) => (/^[A-Za-z]$/.test(c) ? `<i class="mv">${c}</i>` : c);
  const PAREN = "((?:[^()]|\\((?:[^()]|\\([^()]*\\))*\\))*)";  // balanced, two levels deep

  function mathHtml(text) {
    let s = esc(text);
    // Greek letters written out; not inside a name such as geo_eps or beta_init
    s = s.replace(new RegExp(`(?<![\\w])(${Object.keys(GREEK).join("|")})(\\d?)(?![A-Za-z0-9]|_[A-Za-z]{2,})`, "g"), (_, g, d) => GREEK[g] + (d ? `_${d}` : ""));
    s = s.replace(/ψ'/g, "ψ′").replace(/ψ_0(?=[^\w])/g, "ψ_0");
    s = s.replace(/(?<![\w])([EN])0(?![\w.])/g, "$1_0");  // E0 -> E with index 0
    // arrows, comparisons, norms, expectation values
    s = s.replace(/&lt;-(?=\s)/g, "←").replace(/-+&gt;/g, "→").replace(/&lt;=/g, "≤").replace(/&gt;=/g, "≥");
    s = s.replace(/&lt;(ψ′?)\|/g, "⟨$1|").replace(/\|(ψ′?)&gt;/g, "|$1⟩").replace(/&lt;H&gt;/g, "⟨H⟩").replace(/&lt;i\[([^\]]*)\]&gt;/g, "⟨i[$1]⟩");
    s = s.replace(/\|\|/g, "‖").replace(/\bsum(?= [A-Za-zα-ω][_^ ])/g, "Σ").replace(/\bgrad(?= E\b)/g, "∇");
    // 1e-06 -> 10^-6, 2.35e-11 -> 2.35 × 10^-11
    s = s.replace(/(?<![\w.])(\d+(?:\.\d+)?)e([+-]?)0*(\d+)(?![\w])/g, (_, m, sg, e) => `${m === "1" ? "" : m + " × "}10^{${sg === "-" ? "-" : ""}${e}}`);
    // subscripts and superscripts, also behind ) and ‖
    const sub = "\\{[^}]+\\}|(?:ref|new|best|[A-Za-z0-9]{1,2})(?![A-Za-z0-9_])", sup = "\\{[^}]+\\}|[+-]?\\d+|[+*†T](?![A-Za-z])|[a-z](?![A-Za-z])";
    s = s.replace(new RegExp(`(?<![\\w])(argmax|R[XYZ]|[A-Za-zα-ω]|(?<=[)‖]))(?:\\^(${sup}))?_(${sub})(?:\\^(${sup}))?`, "g"), (_, b, p, d, q) => `${letter(b)}<sub>${minus(inner(d))}</sub>${p || q ? `<sup>${minus(inner(p || q))}</sup>` : ""}`);
    s = s.replace(new RegExp(`(?:(?<![\\w])([A-Za-zα-ω])|(?<=[\\w)\\]‖]))\\^(${sup})`, "g"), (_, b, p) => `${b ? letter(b) : ""}<sup>${minus(inner(p))}</sup>`);
    // functions
    s = s.replace(new RegExp(`\\bexp\\(${PAREN}\\)`, "g"), (_, a) => `e<sup>${a.replace(/-/g, "−")}</sup>`);
    s = s.replace(new RegExp(`\\bsqrt\\(${PAREN}\\)`, "g"), (_, a) => `√<span class="root">${a}</span>`);
    return s;
  }
  window.mathHtml = mathHtml;
})();
