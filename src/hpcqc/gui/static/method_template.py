"""A method of your own, as a plugin. Change it, then import it: GUI, step 1, "Import a method", or in the terminal
`hpcqc import-method my_method.py`. The file is kept in plugins/methods/.

This example is ADAPT-QAOA with one other rule: it prefers short operators. ADAPT-QAOA adds the operator with the
largest slope. Here the slope is divided by the number of qubits that the operator touches."""

import numpy as np

from hpcqc.methods.grow.adapt import AdaptPolicy
from hpcqc.methods.registry import add


class ShortOperators(AdaptPolicy):
    defaults = {**AdaptPolicy.defaults, "strength": 1.0}  # a setting of your own; it appears in the GUI, too

    def score(self, s, cands, ctx):
        """One number for every candidate; the largest wins. The class above measures the slopes (and pays for them)."""
        slopes = super().score(s, cands, ctx)
        size = np.array([max(1, len(c.gens[0].support)) for c in cands])
        return slopes / size ** self.p["strength"]


add(
    "short_operators",  # the name of the method, in configs and in the GUI
    ShortOperators,
    1,  # family: 0 fixed circuits, 1 grow from a pool, 2 grow and prune, 3 feedback
    applies={"qubit"},  # which problems: qubit, molecule, feasible (valid tours only), maxcut, tsp, ...
    needs={"cost"},  # the cost layer needs a problem with a cost function
    reference="my own rule",
    doc="ADAPT-QAOA that prefers operators on few qubits",
    params={"cost_layer": True},
    proxy={"maxcut": "adapt_qaoa"},  # its time is estimated like this method
    demo=("maxcut6", {}, "compare it with adapt_qaoa"),
)
