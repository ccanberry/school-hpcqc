"""Circuit IR: a circuit is a list of Op (parametrised exp(-i theta G) or fixed gate) plus a parameter vector.

Op(gen, param, scale, angle): applies exp(-i * scale * theta * gen) with theta = params[param] (or `angle` if
param is None). Several ops may share one parameter (QAOA layers, MVP-CEO, dropout).
Gate-level circuits (VAns, Family 4 adapters) use Gate objects; `gates_to_ops` turns them into Ops:
rx(t) = exp(-i t X/2), ry, rz likewise; cx, cz, h, x, s are FixedGate ops. QASM 2 import/export covers this subset.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import numpy as np

from hpcqc.core.conventions import wire_bit


@dataclass
class Op:
    gen: object
    param: int | None = None
    scale: float = 1.0
    angle: float = 0.0
    tag: str = ""

    def theta(self, params):
        return self.scale * (params[self.param] if self.param is not None else self.angle)


class FixedGate:
    """Clifford-type fixed gate on a statevector (index permutations / signs / 2x2 matrices)."""

    def __init__(self, name, wires, n):
        self.name, self.wires, self.n = name.lower(), tuple(wires), n
        d = 1 << n
        b = np.arange(d, dtype=np.int64)
        self.kind = self.name
        if self.name in ("cx", "cnot"):
            c, t = (wire_bit(w, n) for w in wires)
            self.perm = np.where(b & c, b ^ t, b)
        elif self.name == "x":
            self.perm = b ^ wire_bit(wires[0], n)
        elif self.name == "swap":
            a, c = (wire_bit(w, n) for w in wires)
            ba, bc = (b & a) != 0, (b & c) != 0
            self.perm = np.where(ba != bc, b ^ (a | c), b)
        elif self.name == "cz":
            a, c = (wire_bit(w, n) for w in wires)
            self.sign = np.where((b & a) & (b & c) if False else ((b & a) != 0) & ((b & c) != 0), -1.0, 1.0)
        elif self.name in ("s", "sdg", "z"):
            a = wire_bit(wires[0], n)
            ph = {"s": 1j, "sdg": -1j, "z": -1.0}[self.name]
            self.sign = np.where((b & a) != 0, ph, 1.0)
        elif self.name == "h":
            pass
        else:
            raise ValueError(f"unsupported fixed gate {name}")
        self.support = self.wires

    def apply(self, psi):
        if type(psi) is not np.ndarray:
            from hpcqc.sim.device import on_gpu

            if on_gpu(psi):
                from hpcqc.sim.gpu import fixed_apply

                return fixed_apply(self, psi)
        if hasattr(self, "perm"):
            return psi[self.perm]
        if hasattr(self, "sign"):
            return self.sign * psi
        # Hadamard on one axis
        _n, q = self.n, self.wires[0]
        v = psi.reshape((1 << q, 2, -1))
        a, b = v[:, 0, :], v[:, 1, :]
        out = np.empty_like(v)
        out[:, 0, :] = (a + b) / np.sqrt(2)
        out[:, 1, :] = (a - b) / np.sqrt(2)
        return out.reshape(-1)

    def apply_adj(self, psi):
        if type(psi) is not np.ndarray:
            from hpcqc.sim.device import on_gpu

            if on_gpu(psi):
                from hpcqc.sim.gpu import fixed_apply

                return fixed_apply(self, psi, adjoint=True)
        if hasattr(self, "perm"):
            out = np.empty_like(psi)
            out[self.perm] = psi
            return out
        if hasattr(self, "sign"):
            return np.conj(self.sign) * psi
        return self.apply(psi)

    def dense(self):
        d = 1 << self.n
        I = np.eye(d, dtype=complex)
        return np.stack([self.apply(I[:, k]) for k in range(d)], axis=1)


@dataclass
class Gate:
    name: str
    wires: tuple
    param: int | None = None  # index into params (rotations)
    angle: float | None = None  # fixed angle for rotations if param is None

    def to_dict(self):
        return {"name": self.name, "wires": list(self.wires), "param": self.param, "angle": self.angle}


ROT = {"rx": "X", "ry": "Y", "rz": "Z"}


def gates_to_ops(gates, n):
    from hpcqc.core.generators import PauliSum

    ops = []
    cache = {}
    for g in gates:
        if g.name in ROT:
            key = (g.name, g.wires[0])
            if key not in cache:
                o = ROT[g.name]
                b = wire_bit(g.wires[0], n)
                x = b if o in "XY" else 0
                z = b if o in "YZ" else 0
                cache[key] = PauliSum(f"{o}{g.wires[0]}", n, [(1.0, x, z)])
            ops.append(Op(cache[key], g.param, 0.5, g.angle or 0.0, tag="rot"))
        else:
            ops.append(Op(FixedGate(g.name, g.wires, n), None, tag="fixed"))
    return ops


def to_qasm(gates, n, params):
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];"]
    for g in gates:
        if g.name in ROT:
            t = params[g.param] if g.param is not None else g.angle
            lines.append(f"{g.name}({float(t):.17g}) q[{g.wires[0]}];")
        elif len(g.wires) == 2:
            lines.append(f"{g.name} q[{g.wires[0]}],q[{g.wires[1]}];")
        else:
            lines.append(f"{g.name} q[{g.wires[0]}];")
    return "\n".join(lines)


_QASM_SKIP = ("OPENQASM", "include", "creg", "barrier", "measure", "//")


def _angle(expr):
    """Safe evaluation of a QASM angle: numbers, pi, + - * / ** and parentheses only (adapter output is untrusted)."""
    import ast
    import operator as op

    ops = {
        ast.Add: op.add,
        ast.Sub: op.sub,
        ast.Mult: op.mul,
        ast.Div: op.truediv,
        ast.Pow: op.pow,
        ast.USub: op.neg,
        ast.UAdd: op.pos,
    }

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.Name) and n.id == "pi":
            return float(np.pi)
        if isinstance(n, ast.BinOp) and type(n.op) in ops:
            return ops[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in ops:
            return ops[type(n.op)](ev(n.operand))
        raise ValueError(f"unsupported QASM angle expression: {expr!r}")

    return ev(ast.parse(expr.strip(), mode="eval"))


def from_qasm(text):
    """Parse the supported QASM 2 subset (rx ry rz | cx cz swap | h x s sdg z). Returns (gates, n, params) with one
    parameter per rotation. Any other gate is an error (transpile to this basis first), so nothing is dropped."""
    gates, params, n = [], [], 0
    for line in text.splitlines():
        line = line.strip().rstrip(";").strip()
        if not line or line.startswith(_QASM_SKIP):
            continue
        m = re.match(r"qreg\s+\w+\[(\d+)\]", line)
        if m:
            n = int(m.group(1))
            continue
        m = re.match(r"(rx|ry|rz)\(([^)]*)\)\s+\w+\[(\d+)\]$", line)
        if m:
            params.append(_angle(m.group(2)))
            gates.append(Gate(m.group(1), (int(m.group(3)),), len(params) - 1))
            continue
        m = re.match(r"(cx|cz|swap)\s+\w+\[(\d+)\]\s*,\s*\w+\[(\d+)\]$", line)
        if m:
            gates.append(Gate(m.group(1), (int(m.group(2)), int(m.group(3)))))
            continue
        m = re.match(r"(h|x|s|sdg|z)\s+\w+\[(\d+)\]$", line)
        if m:
            gates.append(Gate(m.group(1), (int(m.group(2)),)))
            continue
        raise ValueError(f"unsupported QASM line (transpile to rx,ry,rz,cx,cz,swap,h,x,s,sdg,z): {line!r}")
    return gates, n, np.array(params)


def circuit_json(ops, params):
    """Serializable description of a circuit (final IR in result files). It is complete for qubit circuits: fixed gates
    carry their wires, and `gens` defines every operator that is not one Pauli string named after itself."""
    from hpcqc.core.generators import pauli_name

    out, gens = [], {}
    for o in ops:
        name, terms = getattr(o.gen, "name", str(o.gen)), getattr(o.gen, "terms", None)
        out.append({"gen": name, "param": o.param, "scale": o.scale, "angle": o.angle, "tag": o.tag})
        if isinstance(o.gen, FixedGate):
            out[-1]["wires"] = list(o.gen.wires)
        elif terms is not None and name not in gens:
            words = [(float(c), pauli_name(x, z, o.gen.n)) for c, x, z in terms]
            if words != [(1.0, name)]:
                gens[name] = " + ".join(f"{c!r} {w}" for c, w in words)
    return {"ops": out, "params": [float(x) for x in params], **({"gens": gens} if gens else {})}


def dumps(ops, params):
    return json.dumps(circuit_json(ops, params))
