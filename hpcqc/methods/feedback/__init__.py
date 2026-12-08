from hpcqc.policy import register
import numpy as np

from hpcqc.methods.feedback.falqon import FalqonPolicy, FqaPolicy, FqaPoolPolicy
from hpcqc.policy import Layer
from hpcqc.sim import numpy_sv as sv

register("falqon", 3, {"maxcut", "tsp", "chain", "feasible", "spin"}, reference="Magann 2022",
         code_source="cross-check PennyLane FALQON demo",
         doc="FALQON: beta_{k+1} = -<i[H_d, H_p]>, no optimiser")(FalqonPolicy)
register("fqa", 3, {"molecule", "hubbard"}, reference="Larsen 2023", code_source="paper (Sec. 2.5, 3.1, 3.2)",
         needs=("driver_start",), doc="FQA: feedback with the driver H_1 / T from its ground state")(FqaPolicy)
register("fqa_multi", 3, {"molecule", "hubbard"}, reference="Larsen 2023", code_source="paper (App. B)",
         needs=("driver_start",), split=True,
         doc="FQA with one feedback angle per commuting group of driver terms")(FqaPolicy)
register("fqa_pool", 3, {"maxcut", "tsp", "chain", "feasible", "molecule", "spin"}, reference="this repo",
         code_source="variant (pre-2026-12-08 fqa, not Larsen's)",
         doc="multi-driver feedback, one angle per pool operator")(FqaPoolPolicy)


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
            raise ValueError("falqon_c needs a problem with separate cost and penalty parts (one-hot TSP)")
        from hpcqc.generators import PauliSum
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
        s.add_layer(Layer(ops, params, name=f"falqonc{s.step + 1}", kind="feedback", trainable=[False] * len(params),
                          meta={"cost": True, "count_zero": True}))
        s.psi, s.E, _ = sv.feedback_step(self.Hp, self.drivers, self.betas, dt, s.psi, ctx.problem.H)
        A = np.asarray(sv.cand_grads(s.psi, self.L, self.drivers))        # <i[H_m^(p), L]> = 2 Im <L H_m^(p)>
        ctx.budget.charge("falqon_feedback", len(self.drivers))
        self.betas = -self.p["K"] * A
        s.info["feedback"] = {"A_max": float(np.max(np.abs(A))), "beta_next": [round(float(b), 5) for b in self.betas]}
        return s


register("falqon_c", 3, {"onehot"}, reference="Rahman 2024", code_source="paper (Sec. 3, Eq. 13, 15)",
         doc="FALQON-C: cost-only circuit, feedback on L = H_c + gamma * penalty")(FalqonC)
