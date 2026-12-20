"""stall_escape = energy (FINDINGS 12): the exact 1-D energy drop of an involutory candidate and its minimiser."""

import numpy as np

from hpcqc.core.policy import Ctx, grow
from hpcqc.methods.registry import make_policy
from hpcqc.problems import make_problem
from hpcqc.sim import numpy_sv as sv


def test_energy_scores_match_brute_force():
    pr = make_problem({"preset": "maxcut6"})
    pol = make_policy("adapt_qaoa", stall_escape="energy", stop_rule="relative")
    ctx = Ctx(pr)
    rng = np.random.default_rng(0)
    psi = rng.normal(size=pr.d) + 1j * rng.normal(size=pr.d)
    psi /= np.linalg.norm(psi)
    gens = [g for g in pr.pool("multi_qubit") if getattr(g, "involutory", False)][:12]
    g = sv.cand_grads(psi, pr.H, gens)
    pol._rel, pol._dH, pol._dH0 = np.zeros(len(gens)), 1.0, 1.0

    class C:
        def __init__(self, name):
            self.name = name

    class S:
        info = {}

    drop = pol._energy_scores(psi, gens, g, [C(x.name) for x in gens], S(), ctx)
    E0 = float(np.vdot(psi, pr.H.matvec(psi)).real)
    th = np.linspace(0, np.pi, 4001)
    for j, G in enumerate(gens):
        E = [float(np.vdot(p, pr.H.matvec(p)).real) for p in (G.expm(t, psi) for t in th)]
        assert abs((E0 - min(E)) - drop[j]) < 1e-6, (G.name, E0 - min(E), drop[j])
        p = G.expm(pol._esc["theta"][j], psi)
        assert abs(float(np.vdot(p, pr.H.matvec(p)).real) - (E0 - drop[j])) < 1e-9


def test_stall_escape_runs_and_defaults_off():
    pr = make_problem({"preset": "maxcut6"})
    assert make_policy("adapt_qaoa").p["stall_escape"] is None
    s = grow(make_policy("adapt_qaoa", stall_escape="energy", stall_tau=1.0, stop_rule="relative", stop_delta=0.0,
                         stop_tau=0.0, p_max=4), Ctx(pr))
    assert len(s.layers) == 4
    assert any("stall_escape" in str((h.get("extra") or {})) for h in s.history)


def test_device_auto_falls_back_to_cpu_when_the_gpu_is_full(monkeypatch):
    from hpcqc.sim import device

    class FullGPU:
        class ndarray:  # noqa: N801
            pass

        @staticmethod
        def asarray(a):
            raise MemoryError("out of memory")

        @staticmethod
        def get_default_memory_pool():
            raise RuntimeError

    monkeypatch.setattr(device, "_CP", FullGPU)
    monkeypatch.setattr(device, "_MODE", "auto")
    monkeypatch.setattr(device, "_MIN_DIM", 1)
    monkeypatch.setattr(device, "FALLBACKS", [])
    psi = np.ones(4, complex)
    out = device.put(psi)
    assert out is not None and isinstance(out, np.ndarray) and device._MODE == "cpu" and device.FALLBACKS
