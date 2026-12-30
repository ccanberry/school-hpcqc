"""FALQON-C (Rahman, Karabacak, Wisniewski 2024, arXiv:2406.08169): constraint-aware FALQON."""

import numpy as np

from hpcqc.core.policy import Layer
from hpcqc.methods.feedback.falqon import FalqonPolicy


class FalqonC(FalqonPolicy):
    """FALQON-C (Rahman, Karabacak, Wisniewski 2024, arXiv:2406.08169, Sec. 3):
    circuit layer  M(zeta_k) C,  C = exp(-i dt H_c) with the COST ONLY,  M = prod_p exp(-i zeta_p dt H_m^(p));
    Lyapunov operator L = H_c + gamma * H_pen (H_pen = sum of the squared equality constraints, [L, H_c] = 0);
    feedback  zeta^(p)_{k+1} = -K f(<psi_k| i[H_m^(p), L] |psi_k>), f = identity (standard Lyapunov controller);
    zeta_1 = 0. Paper's simulation: one controller per qubit (H_m^(p) = X_p), K = 1, dt = 0.02, start |+>^n.
    gamma defaults to the problem's penalty weight (L then equals the penalty Hamiltonian H of plain FALQON,
    which is what makes the two comparable, as in the paper's Sec. 4)."""

    defaults = dict(FalqonPolicy.defaults, dt=0.02, drivers="x_single", gamma=None, K=1.0)

    def init_state(self, ctx):
        pr = ctx.problem
        s = super().init_state(ctx)
        parts = getattr(pr, "parts", None)
        if not parts:
            raise ValueError("falqon_c needs a problem with separate cost and penalty parts (one-hot TSP, qcbo)")
        from hpcqc.core.generators import PauliSum

        g = parts["penalty_weight"] if self.p["gamma"] is None else float(self.p["gamma"])
        self.Hp = parts["cost"]
        self.L = PauliSum("L", pr.n, list(parts["cost"].terms) + [(g * c, x, z) for c, x, z in parts["penalty"].terms])
        return s

    def hint_generators(self, ctx):
        pr = ctx.problem
        drv = self.p.get("drivers")
        return [pr.parts["cost"]] + (pr.pool(drv) if isinstance(drv, str) else [pr.mixer])

    def accept(self, s, chosen, ctx):
        dt = self.p["dt"]
        ops = [(self.Hp, 0, 1.0, 0.0)]
        params = [dt]
        for j, D in enumerate(self.drivers):
            ops.append((D, len(params), 1.0, 0.0))
            params.append(self.betas[j] * dt)
        s.add_layer(
            Layer(
                ops,
                params,
                name=f"falqonc{s.step + 1}",
                kind="feedback",
                trainable=[False] * len(params),
                meta={"cost": True, "count_zero": True},
            )
        )
        s.psi, s.E, _ = ctx.engine.feedback_step(self.Hp, self.drivers, self.betas, dt, s.psi, ctx.problem.H)
        A = np.asarray(ctx.engine.cand_grads(s.psi, self.L, self.drivers))  # <i[H_m^(p), L]> = 2 Im <L H_m^(p)>
        ctx.budget.charge("falqon_feedback", 2 * len(self.drivers))  # each value is the slope of one driver
        self.betas = -self.p["K"] * A
        s.info["feedback"] = {"A_max": float(np.max(np.abs(A))), "beta_next": [round(float(b), 5) for b in self.betas]}
        return s
