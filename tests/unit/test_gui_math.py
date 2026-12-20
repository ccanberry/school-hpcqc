"""The page's formula formatter (gui/static/math.js), run with Node: formulas become real ones, names stay names."""

import json
import shutil
import subprocess

import pytest

from hpcqc import paths

JS = paths.ROOT / "src" / "hpcqc" / "gui" / "static" / "math.js"
CASES = {
    "g_j": '<i class="mv">g</i><sub>j</sub>',
    "|F^-1 g|": '|<i class="mv">F</i><sup>−1</sup> g|',
    "exp(-i theta G_j)": 'e<sup>−i θ <i class="mv">G</i><sub>j</sub></sup>',
    "gamma0 and beta_{k+1}": "γ<sub>0</sub> and β<sub>k+1</sub>",
    "<psi'| H |psi'>": "⟨ψ′| H |ψ′⟩",
    "error < 1e-06": "error &lt; 10<sup>−6</sup>",
    "sum g_j^2": 'Σ <i class="mv">g</i><sub>j</sub><sup>2</sup>',
    # names of parameters, methods, pools and operators are left alone
    "p_max geo_eps init_beta beta_init": "p_max geo_eps init_beta beta_init",
    "adapt_qaoa 'ceo_ovp' x_plus a_b_c": "adapt_qaoa 'ceo_ovp' x_plus a_b_c",
    "MVP[q03-78,q07-38] d23-45": "MVP[q03-78,q07-38] d23-45",
    "<script>alert(1)</script>": "&lt;script&gt;alert(1)&lt;/script&gt;",
}


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_formulas():
    code = f"global.window = {{}}; require({json.dumps(str(JS))}); console.log(JSON.stringify({json.dumps(list(CASES))}.map(window.mathHtml)))"  # noqa: E501
    got = json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout)
    assert dict(zip(CASES, got, strict=True)) == CASES
