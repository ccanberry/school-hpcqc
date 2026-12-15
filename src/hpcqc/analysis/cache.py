"""Disk cache of parsed result folders (GUI Results / Explore / Live, `hpcqc figures`, `compare`, ...).

Reading the 480 run files of results/thesis/e1_maxcut takes about 2.5 s (93 MB on the Windows drive) and building the
step table another 3 s. The tables are kept per folder in ~/.cache/hpcqc/analysis (or $HPCQC_CACHE/analysis), keyed by
the name, modification time and size of every run file and by the source of the code that builds the tables, so a new,
changed or deleted run file or a code change rebuilds them. The run JSONs stay the only source: deleting the cache
folder loses nothing. HPCQC_NO_ANALYSIS_CACHE=1 switches it off.
"""

from __future__ import annotations

import hashlib
import os
import pickle
import tempfile

MIN_BYTES = 1_000_000  # smaller folders parse faster than the cache file is written


def _dir() -> str:
    d = os.path.join(os.environ.get("HPCQC_CACHE", os.path.expanduser("~/.cache/hpcqc")), "analysis")
    os.makedirs(d, exist_ok=True)
    return d


def stats(files) -> list[tuple[str, int, int]]:
    """(path, mtime_ns, size) of every file; a file that vanished meanwhile is left out."""
    out = []
    for f in files:
        try:
            s = os.stat(f)
        except OSError:
            continue
        out.append((f, s.st_mtime_ns, s.st_size))
    return out


_SRC: dict[tuple, str] = {}


def code_key(*modules) -> str:
    """Hash of the source files of the modules that build a table: editing them invalidates what they built."""
    k = tuple(m.__name__ for m in modules)
    if k not in _SRC:
        h = hashlib.sha1()
        for m in modules:
            with open(m.__file__, "rb") as f:
                h.update(f.read())
        _SRC[k] = h.hexdigest()
    return _SRC[k]


def _path(kind: str, where: str) -> str:
    return os.path.join(_dir(), f"{kind}-{hashlib.sha1(os.path.realpath(where).encode()).hexdigest()[:16]}.pkl")


def read(kind: str, where: str):
    try:
        with open(_path(kind, where), "rb") as f:
            return pickle.load(f)
    except Exception:  # noqa: BLE001 - missing, truncated, or written by another pandas version: rebuild
        return None


def write(kind: str, where: str, obj) -> None:
    """Atomic: a reader sees the old file or the new one, never half of one. A full disk only costs the cache."""
    path = _path(kind, where)
    try:
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, path)
        except BaseException:
            os.unlink(tmp)
            raise
    except OSError:
        pass


def cached(kind: str, where: str, files, key: str, build):
    """build() for the run files `files` of the folder `where`, or the stored result if no file changed since."""
    if os.environ.get("HPCQC_NO_ANALYSIS_CACHE"):
        return build()
    st = stats(files)
    if sum(s for _, _, s in st) < MIN_BYTES:
        return build()
    sig = (key, tuple(st))
    hit = read(kind, where)
    if hit is not None and hit[0] == sig:
        return hit[1]
    out = build()
    write(kind, where, (sig, out))
    return out
