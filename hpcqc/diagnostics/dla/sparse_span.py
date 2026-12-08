"""Sparse row space over GF(p) in fully reduced echelon form (exact, Python integers).

Why: bases of Pauli-sentence Lie closures are extremely sparse in the Pauli-string basis (heis8 / exchange pool,
dim 3136 over 8064 strings: 4.5 nonzeros per row, density 0.06%). A dense echelon spends its time on zeros and
streams the whole basis through memory for every batch. Here
    rows      pivot column -> {column: value} (the pivot entry is 1; every row is 0 on all other pivot columns)
    colrows   non-pivot column -> set of pivots whose row has a nonzero there (for the back-substitution)
reduce(v) needs one pass over the pivot columns in supp(v) (fully reduced form), and adding a row only touches
the rows that contain its pivot column. Columns are arbitrary hashable keys (here: Pauli string keys x<<n | z).
"""
from __future__ import annotations

from collections import defaultdict


class SparseSpan:
    def __init__(self, p: int):
        self.p = p
        self.rows: dict[int, dict[int, int]] = {}
        self.colrows: dict[int, set[int]] = defaultdict(set)
        self.nnz = 0

    @property
    def dim(self) -> int:
        return len(self.rows)

    def reduce(self, v: dict[int, int]) -> dict[int, int]:
        p, rows = self.p, self.rows
        v = dict(v)
        for c in [c for c in v if c in rows]:          # pivots in supp(v); subtractions never touch other pivots
            a = v.pop(c)
            for col, val in rows[c].items():
                if col == c:
                    continue
                nv = (v.get(col, 0) - a * val) % p
                if nv:
                    v[col] = nv
                else:
                    v.pop(col, None)
        return v

    def contains(self, v: dict[int, int]) -> bool:
        return not self.reduce(v)

    def add(self, v: dict[int, int]) -> bool:
        p = self.p
        r = self.reduce(v)
        if not r:
            return False
        c0 = min(r)
        inv = pow(r[c0], p - 2, p)
        r = {col: val * inv % p for col, val in r.items()}
        # back-substitution: clear column c0 from every row that has it
        for q in self.colrows.pop(c0, ()):
            row = self.rows[q]
            a = row.pop(c0)
            self.nnz -= 1
            for col, val in r.items():
                if col == c0:
                    continue
                old = row.get(col, 0)
                nv = (old - a * val) % p
                if nv:
                    if not old:
                        self.colrows[col].add(q)
                        self.nnz += 1
                    row[col] = nv
                elif old:
                    del row[col]
                    self.colrows[col].discard(q)
                    self.nnz -= 1
        self.rows[c0] = r
        for col in r:
            if col != c0:
                self.colrows[col].add(c0)
        self.nnz += len(r)
        return True

    def add_many(self, vs, limit: int | None = None) -> list[int]:
        out = []
        for i, v in enumerate(vs):
            if self.add(v):
                out.append(i)
                if limit is not None and self.dim >= limit:
                    break
        return out

    def fill(self) -> float:
        """Average nonzeros per row."""
        return self.nnz / max(1, self.dim)
