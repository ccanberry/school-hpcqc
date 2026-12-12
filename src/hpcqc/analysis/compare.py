"""Figures from result JSON files only (plan rule: no figure from in-memory state)."""

from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load_dir(d):
    out = []
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        try:
            out.append(json.load(open(f, encoding="utf-8")))
        except Exception:
            pass
    return out


def quality_key(rec):
    m = rec["steps"][-1]["metrics"] if rec["steps"] else {}
    for k in ("err", "r", "p1"):
        if k in m:
            return k
    return "E"


def compare_dir(d, out=None):
    """One figure per problem: quality vs budget, dim g vs step, metric rank vs step."""
    recs = load_dir(d)
    by_prob = defaultdict(list)
    for r in recs:
        by_prob[r["problem"]["name"]].append(r)
    paths = []
    for pname, rs in by_prob.items():
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
        key = quality_key(rs[0])
        for r in rs:
            lab = r["method"]["name"] + (
                "" if not r["method"]["params"].get("pool") else f"[{r['method']['params']['pool']}]"
            )
            st = r["steps"]
            b = [x["budget"] for x in st]
            q = [abs(x["metrics"].get(key, x["E"])) if key == "err" else x["metrics"].get(key, x["E"]) for x in st]
            ax[0].plot(b, q, marker=".", label=lab)
            k = [x["step"] for x in st]
            dims = [(x.get("dla") or {}).get("dim") or (x.get("dla") or {}).get("lower_bound") for x in st]
            ax[1].plot(k, dims, marker=".", label=lab)
            ax[2].plot(k, [x.get("metric_rank") for x in st], marker=".", label=lab)
        if key == "err":
            ax[0].set_yscale("log")
            ax[0].axhline(1.6e-3, color="gray", ls=":", lw=1)
        ax[0].set_xlabel("budget (units)")
        ax[0].set_ylabel(key)
        ax[1].set_xlabel("step")
        ax[1].set_ylabel("dim g_k (exact; lower bound if capped)")
        ax[1].set_yscale("log")
        ax[2].set_xlabel("step")
        ax[2].set_ylabel("metric rank")
        ax[0].legend(fontsize=7)
        fig.suptitle(pname)
        fig.tight_layout()
        p = os.path.join(out or d, f"compare_{pname}.png")
        fig.savefig(p, dpi=120)
        plt.close(fig)
        paths.append(p)
    return paths
