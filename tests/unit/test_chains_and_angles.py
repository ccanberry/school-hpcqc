"""Spin chains (ring, field, unequal bonds), the operator list of Van Dyke 2024, HVA, multi-angle QAOA, and the
shortcut of NoVa-ADAPT."""

import numpy as np
import pytest

from hpcqc.experiments.config import expand, load_config
from hpcqc.experiments.runner import run_one
from hpcqc.problems.base import make_problem


@pytest.fixture
def run(tmp_path):
    """run(problem, method) -> record of one run"""

    def one(problem, method):
        cfg = load_config(
            {
                "name": "t",
                "problems": [problem],
                "methods": [method],
                "trace": {"verbosity": 0, "file": False},
                "optimizers": [{"name": "bfgs", "gtol": 1e-6, "maxiter": 500}],
                "diagnostics": {"dla": {"enabled": False}, "metric_rank": False},
                "output": {"dir": str(tmp_path), "plots": False, "events": False},
            }
        )
        (r,) = expand(cfg)[0]
        return run_one(r, cfg)

    return one


def dense(n, delta, h, ring, J=None):
    X, Y, Z = np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1]).astype(complex)

    def op(d):
        m = np.eye(1)
        for q in range(n):
            m = np.kron(m, d.get(q, np.eye(2)))
        return m

    B = [(i, (i + 1) % n) for i in range(n if ring else n - 1)]
    J = np.ones(len(B)) if J is None else J
    H = sum(w * c * op({a: P, b: P}) for (a, b), w in zip(B, J) for P, c in ((X, 1), (Y, 1), (Z, delta)))
    return H + h * sum(op({q: Z}) for q in range(n))


@pytest.mark.parametrize("ring,h", [(False, 0.0), (True, 0.0), (True, 1.0)])
def test_heisenberg_energy(ring, h):
    pr = make_problem(dict(type="heisenberg", n=6, delta=0.5, periodic=ring, h=h))
    assert pr.E0 == pytest.approx(np.linalg.eigvalsh(dense(6, 0.5, h, ring))[0], abs=1e-9)


def test_heisenberg_unequal_bonds():
    pr = make_problem(dict(type="heisenberg", n=6, delta=1.0, spread=0.5, seed=9500))
    J = np.array(pr.meta["bonds"])
    assert len(set(J.round(9))) == 5 and J.min() >= 0.5 and J.max() <= 1.5
    assert pr.E0 == pytest.approx(np.linalg.eigvalsh(dense(6, 1.0, 0.0, False, J))[0], abs=1e-9)


def test_old_chain_is_unchanged():
    pr = make_problem(dict(type="heisenberg", n=6, delta=1.5))
    assert pr.name == "heis6" and pr.meta == {"delta": 1.5, "start": "neel"}


@pytest.mark.parametrize("ring,size", [(True, 80), (False, 62)])
def test_tiled_pool(ring, size):
    pool = make_problem(dict(type="heisenberg", n=8, delta=1.0, periodic=ring)).pool("tiled")
    assert len(pool) == len({g.name for g in pool}) == size
    for g in pool:  # one X, one Y, at most one Z, all on three neighbouring spins
        letters = "".join(c for c in g.name if c.isalpha())
        assert letters.count("X") == letters.count("Y") == 1 and len(letters) <= 3


GROW = dict(name="adapt_vqe", params=dict(ties="first", p_max=40, eps=1e-5, stop_at_target=True))


@pytest.mark.parametrize(
    "p,stops", [(dict(delta=0.5, periodic=True), True), (dict(delta=1.15), True), (dict(delta=1.3), False)]
)
def test_growing_stops_in_perfect_pairs(run, p, stops):
    """statement on perfect pairs: limit 1 on a ring and 1 / cos(pi / 5) = 1.236 on an open chain of 8"""
    E = run(dict(type="heisenberg", n=8, **p), GROW)["final"]["E"]
    assert (abs(E + 4 * (2 + p["delta"])) < 1e-6) == stops


def test_hva_is_exact_on_the_ising_ring(run):
    r = run(
        dict(type="tfim", n=6, h=1.0, J=1.0, coupling="X", periodic=True),
        dict(name="hva", params=dict(p_max=3, stop_at_target=False)),
    )
    assert abs(r["final"]["metrics"]["err"]) < 1e-6


def test_hva_starts_from_pairs(run):
    r = run(dict(type="heisenberg", n=6, delta=0.5), dict(name="hva", params=dict(p_max=1)))
    assert r["steps"][0]["E"] == pytest.approx(-3 * 2.5, abs=1e-9) and r["steps"][1]["E"] < -7.6


@pytest.mark.parametrize("start", ["small", "ramp", "eighths"])
def test_multi_angle_qaoa(run, start):
    spec = dict(type="maxcut", n=6, graph="3regular", weighted=True, seed=9000)
    r = run(spec, dict(name="ma_qaoa", params=dict(layers=2, start=start)))
    pr = make_problem(spec)
    k = len(pr.meta["edges"]) + 6
    assert r["final"]["n_params"] == 2 * k and r["final"]["E"] < r["steps"][0]["E"] - 0.1


@pytest.mark.parametrize("name", ["nova_adapt", "nova_adapt_newton"])
@pytest.mark.parametrize(
    "spec",
    [
        dict(type="maxcut", n=6, graph="er", p=0.5, weighted=True, seed=9000),
        dict(type="tsp", cities=5, encoding="feasible", seed=9000),
    ],
)
def test_nova_shortcut(run, name, spec):
    """the stored state after many steps is the state of the whole circuit"""
    from hpcqc.core.ir import Op
    from hpcqc.experiments.replay import _generators
    from hpcqc.sim import numpy_sv as SV

    r = run(spec, dict(name=name, params=dict(ties="first", p_max=30, nova_eta=0.1)))
    pr = make_problem(spec)
    get = _generators(pr, r)
    psi = SV.run(
        [Op(get(o["gen"]), o["param"], o["scale"], o["angle"], o.get("tag", "")) for o in r["circuit"]["ops"]],
        np.asarray(r["circuit"]["params"], float),
        pr.psi0,
    )
    assert pr.energy(psi) == pytest.approx(r["final"]["E"], abs=1e-12)


def test_vans_can_stop_at_the_target(run):
    r = run(
        dict(type="tfim", n=4, h=1.0, J=0.5, coupling="X", periodic=True),
        dict(name="vans", params=dict(iterations=60, seed=1, stop_at_target=True)),
    )
    assert len(r["steps"]) < 61 and r["steps"][-1]["reached"]


def test_idle_gates_are_left_out_where_the_paper_does_it(run):
    """multi-angle QAOA (angle zero) and PECT (outside the active subset): counted without these gates; both numbers
    are in the record"""
    spec = dict(type="maxcut", n=6, graph="3regular", weighted=True, seed=9000)
    edges = len(make_problem(spec).meta["edges"])
    r = run(spec, dict(name="ma_qaoa", params=dict(layers=3)))
    x, w = (
        np.asarray(r["circuit"]["params"]).reshape(3, -1)[:, :edges],
        np.array([w for w in make_problem(spec).meta["weights"]]),
    )
    s = r["steps"][-1]
    assert s["cnots_all_gates"] == 6 * edges and s["cnots"] < s["cnots_all_gates"]
    scale = [
        t.c[0] for t in __import__("hpcqc.methods.static.qaoa", fromlist=["x"]).single_terms(make_problem(spec).HC)
    ]
    assert s["cnots"] == 2 * int((np.round(x * scale, 3) != 0).sum()) and len(w) == edges
    r = run(spec, dict(name="pect", params=dict(p=6, rounds=3)))
    on = np.asarray(r["circuit"]["params"])[::2] != 0
    assert r["steps"][-1]["cnots_all_gates"] == 12 * edges and r["steps"][-1]["cnots"] == 2 * edges * int(on.sum())
    r = run(spec, dict(name="qaoa", params=dict(p=2)))
    assert "cnots_all_gates" not in r["steps"][-1]


def test_idle_gates_of_pect_on_tours_and_molecules(run):
    for spec in (dict(type="tsp", cities=5, encoding="feasible", seed=9000), dict(type="molecule", name="H2")):
        s = run(spec, dict(name="pect", params=dict(p=4, rounds=2)))["steps"][-1]
        assert 0 < s["cnots"] < s["cnots_all_gates"]
