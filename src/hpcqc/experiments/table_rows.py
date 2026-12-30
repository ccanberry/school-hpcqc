"""Tables with one row per run (labels.csv, replay_*.csv): which rows stay when only the missing ones are computed."""

from __future__ import annotations

import csv
import os


def keep(table: str, files: list[str], good=lambda row: True) -> tuple[list[dict], list[str]]:
    """(rows of `table` that stay, run files that need a new row). A row stays if its run file is still there and has
    not changed since the table was written, and if good(row)."""
    if not os.path.exists(table):
        return [], list(files)
    written = os.path.getmtime(table)
    with open(table, encoding="utf-8") as f:
        old = {r["run"]: r for r in csv.DictReader(f)}
    name = {f: os.path.splitext(os.path.basename(f))[0] for f in files}
    stay = {n for f, n in name.items() if n in old and os.path.getmtime(f) <= written and good(old[n])}
    return [r for n, r in old.items() if n in stay], [f for f in files if name[f] not in stay]
