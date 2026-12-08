from hpcqc.policy import register
from hpcqc.methods.static.qaoa import QaoaPolicy, LayerwisePolicy, HeaVqePolicy

register("qaoa", 0, {"maxcut", "tsp", "chain", "feasible"}, reference="Farhi 2014", code_source="this repo",
         doc="fixed-depth QAOA, all layers optimised together")(QaoaPolicy)
register("qaoa_layerwise", 0, {"maxcut", "tsp", "chain", "feasible"}, reference="spec control",
         code_source="this repo", doc="layerwise QAOA: one fixed-mixer layer per step, re-optimise all")(LayerwisePolicy)
register("hea_vqe", 0, {"qubit", "molecule"}, reference="Kandala 2017", code_source="this repo",
         doc="hardware-efficient ansatz (Rot + CNOT ring)")(HeaVqePolicy)
