"""FALQON with larger time steps, implemented from Huang et al. 2026 (arXiv:2609.32433, Eq. 9-15, Algorithms 2 and 3);
the second-order rule is the one of Arai et al. 2024 (arXiv:2407.17810).

    A = <i[H_d, H_p]>,   B = <[[H_d, H_p], H_d]> / 2,   C = <[[H_d, H_p], H_p]>
SO-FALQON    beta_(k+1) = -A, or -(A + dt C) / (2 dt |B|) if that is smaller in size. The absolute value matters:
             for B < 0 Arai et al. change the sign of the formula (text below Eq. 11), otherwise the step goes to the
             top of the curve. On their graphs with equal weights B was always positive; on tours it is mostly negative
             (found on 28 December 2026, FINDINGS 25.79; before that we used B without the absolute value).
BLS-FALQON   beta_(k+1) = -A as in FALQON; if the energy of the new layer is higher than before, its angle is multiplied
             by tau = -1/4 (turned around and made smaller) until the energy does not rise. As in Algorithm 3, A is the
             one measured BEFORE the correction (only the energy is measured again); remeasure = True takes A after it.
Units: A costs 1 per layer as in FALQON; SO-FALQON pays 2 more for B and C; BLS-FALQON 1 more per repeated layer (the
energy of a normal layer comes for free: its terms are measured together with A)."""

from __future__ import annotations

import numpy as np

from hpcqc.core.policy import Layer
from hpcqc.methods.feedback.falqon import FalqonPolicy


def second_order(psi, Hp, Hd):
    """(A, B, C) of a state"""
    u, v = Hp.matvec(psi), Hd.matvec(psi)
    A = 2 * np.vdot(u, v).imag
    B = np.vdot(v, Hp.matvec(v)).real - np.vdot(u, Hd.matvec(v)).real
    C = 2 * np.vdot(v, Hp.matvec(u)).real - 2 * np.vdot(u, Hd.matvec(u)).real
    return float(A), float(B), float(C)


class _OneDriver(FalqonPolicy):
    def _append(self, s, beta):
        dt = self.p["dt"]
        s.add_layer(
            Layer(
                [(self.Hp, 0, 1.0, 0.0), (self.drivers[0], 1, 1.0, 0.0)],
                [dt, beta * dt],
                name=f"falqon{s.step + 1}",
                kind="feedback",
                trainable=[False, False],
                meta={"cost": True, "count_zero": True},
            )
        )

    def init_state(self, ctx):
        s = super().init_state(ctx)
        if len(self.drivers) != 1:
            raise ValueError("this method is defined for one driver")
        return s


class SoFalqon(_OneDriver):
    """Second-order FALQON (Arai et al. 2024)."""

    def accept(self, s, chosen, ctx):
        dt = self.p["dt"]
        s.psi, s.E, _ = ctx.engine.feedback_step(self.Hp, self.drivers, self.betas, dt, s.psi, ctx.problem.H)
        self._append(s, float(self.betas[0]))
        A, B, C = second_order(s.psi, self.Hp, self.drivers[0])
        ctx.budget.charge("falqon_feedback", 4)  # the slope A (2) and the expectation values B and C
        first, second = -A, -(A + dt * C) / (2 * dt * abs(B)) if abs(B) > 1e-14 else np.inf
        self.betas = np.array([first if abs(first) < abs(second) else second])
        s.info["feedback"] = {"A": A, "B": B, "C": C, "beta_next": float(self.betas[0]),
                              "rule": "first" if abs(first) < abs(second) else "second"}  # fmt: skip
        return s


class BlsFalqon(_OneDriver):
    """FALQON with a step back when the energy rises (Huang et al. 2026)."""

    defaults = dict(FalqonPolicy.defaults, tau=-0.25, tries=30, remeasure=False)

    def accept(self, s, chosen, ctx):
        dt, H, old, before, n = self.p["dt"], ctx.problem.H, s.psi, s.E, 0
        if before is None or not s.layers:
            before = float(np.vdot(old, H.matvec(old)).real)
        while True:
            psi, E, now = ctx.engine.feedback_step(self.Hp, self.drivers, self.betas, dt, old, H)
            if n == 0 or self.p["remeasure"]:
                A = now
            if E <= before + 1e-12 * max(1.0, abs(before)) or n >= self.p["tries"]:
                break
            self.betas, n = self.p["tau"] * self.betas, n + 1
        s.psi, s.E = psi, E
        self._append(s, float(self.betas[0]))
        # the slope A (2 units), n energies, and A again if asked for
        ctx.budget.charge("falqon_feedback", 2 + n + 2 * bool(n and self.p["remeasure"]))
        s.info["feedback"] = {"A": float(A[0]), "beta": float(self.betas[0]), "steps_back": n,
                              "beta_next": -float(A[0])}  # fmt: skip
        self.betas = -A
        return s
