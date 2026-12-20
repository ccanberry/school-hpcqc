"""Find a method's paper: the local PDF in the Thesis folder's Papers/ (if present) and its arXiv id.

Sources, read-only: <Thesis>/Papers/INDEX_OF_PAPERS.md (file -> arXiv id), <Thesis>/Papers/**/*.pdf, and the thesis
bibliography <Thesis>/turkish/bibliography.bib (first author, year, title, eprint). A method's catalogue reference
"Surname YYYY" is matched to the bibliography by first-author surname and year; then the PDF by arXiv id (index
table or file name) or by "SurnameYYYY" in the file name. Nothing is downloaded.
"""

from __future__ import annotations

import os
import re
import unicodedata
from functools import lru_cache

from hpcqc import paths

THESIS = os.environ.get("HPCQC_THESIS") or str(paths.ROOT.parent)
PAPERS = os.path.join(THESIS, "Papers")
if not os.path.isdir(PAPERS) and os.path.isdir(os.path.join(str(paths.ROOT), "Papers")):
    PAPERS = os.path.join(str(paths.ROOT), "Papers")  # installed copy: <data folder>/Papers (optional)
BIBS = [os.path.join(THESIS, "turkish", "bibliography.bib"), os.path.join(THESIS, "english", "bibliography.bib"),
        os.path.join(str(paths.ROOT), "data", "bibliography.bib")]  # the last: what the installer ships


def _norm(s: str) -> str:
    s = re.sub(r"\\['`^\"~=.uvHc]\{?(\w)\}?", r"\1", s)  # LaTeX accents {\'e} -> e
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())


@lru_cache(maxsize=1)
def bibliography() -> list[dict]:
    out = []
    for path in BIBS:
        if not os.path.exists(path):
            continue
        text = open(path, encoding="utf-8", errors="replace").read()
        for m in re.finditer(r"@\w+\{([^,]+),(.*?)\n\}", text, re.S):
            key, body = m.group(1).strip(), m.group(2)

            def field(name, body=body):
                f = re.search(rf"\b{name}\s*=\s*\{{(.*?)\}}\s*,?\s*$", body, re.S | re.M)
                return re.sub(r"\\\W|[{}]", "", " ".join(f.group(1).split())) if f else None

            author = field("author") or ""
            first = author.split(" and ")[0]
            surname = first.split(",")[0] if "," in first else (first.split()[-1] if first.split() else "")
            out.append({"key": key, "surname": surname, "year": field("year"), "title": field("title"),
                        "authors": author, "journal": field("journal") or field("booktitle"),
                        "eprint": field("eprint"), "doi": field("doi")})  # fmt: skip
        if out:
            break
    return out


@lru_cache(maxsize=1)
def local_pdfs() -> dict:
    """{arXiv id or file stem: path relative to Papers/} for the PDFs in Papers/ and its topic subfolders."""
    out = {}
    if not os.path.isdir(PAPERS):
        return out
    files = []  # Papers/<group>/R##_Name.pdf since 2026-12-13; folders starting with "_" (tools, screenshots) skipped
    for d, sub, fs in os.walk(PAPERS):
        sub[:] = sorted(s for s in sub if not s.startswith("_"))
        rel = os.path.relpath(d, PAPERS)
        pdfs = [f for f in sorted(fs) if f.lower().endswith(".pdf")]
        files += [f if rel == "." else f"{rel}/{f}".replace(os.sep, "/") for f in pdfs]
    idx = os.path.join(PAPERS, "INDEX_OF_PAPERS.md")
    if os.path.exists(idx):
        for ln in open(idx, encoding="utf-8", errors="replace"):
            f = re.search(r"\(\./([^)]+\.pdf)\)", ln)
            a = re.search(r"arxiv\.org/abs/([0-9]{4}\.[0-9]{4,5})", ln)
            if f and a and f.group(1) in files:
                out[a.group(1)] = f.group(1)
    for f in files:
        name = os.path.basename(f)
        a = re.match(r"([0-9]{4}\.[0-9]{4,5})", name)
        if a:
            out.setdefault(a.group(1), f)
        out[os.path.splitext(name)[0]] = f
    return out


def paper_for(reference: str) -> dict:
    """{"title", "authors", "year", "journal", "arxiv", "doi", "pdf" (file name in Papers/ or None)}."""
    m = re.match(r"\s*([A-Za-z\u00C0-\u024F'\-]+)(?: et al\.?)?\s*,?\s*(\d{4})", reference or "")
    if not m:
        return {}
    sur, year = _norm(m.group(1)), m.group(2)
    hit = next((b for b in bibliography() if _norm(b["surname"]) == sur and b["year"] == year), None)
    if hit is None:  # preprint year vs publication year differ by one in some entries
        hit = next((b for b in bibliography() if _norm(b["surname"]) == sur
                    and b["year"] and abs(int(b["year"]) - int(year)) == 1), None)  # fmt: skip
    out = dict(hit or {}, year=(hit or {}).get("year") or year)
    pdfs = local_pdfs()
    pdf = pdfs.get(out.get("eprint") or "")
    if pdf is None:
        tag = _norm(m.group(1)) + year
        pdf = next((f for k, f in pdfs.items() if tag in _norm(k)), None)
    out["pdf"] = pdf
    out["arxiv"] = out.pop("eprint", None)
    return out
