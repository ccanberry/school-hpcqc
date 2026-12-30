"""A config can name the folder with the integrals of its molecules (`integrals`), so that a run can be repeated from
its YAML file alone, in the terminal and in the GUI."""

import pickle

import pytest

from hpcqc.experiments.config import problem_id
from hpcqc.problems import molecules as M
from hpcqc.problems.base import make_problem

SPEC = dict(type="molecule", name="H2", bond=0.75)


def test_the_name_of_the_run_stays():
    assert problem_id({**SPEC, "integrals": "some/folder"}) == problem_id(SPEC)


def test_the_folder_is_used(tmp_path):
    terms, const, nq, nel, exc = M.hamiltonian_terms("H2", 0.75)
    for kind, data in (("mol", (terms, const + 1.0, nq, nel, exc)), ("fermi", M.fermionic_terms("H2", 0.75))):
        with open(tmp_path / f"{kind}_H2_0.7500.pkl", "wb") as f:
            pickle.dump(data, f)
    here, there = make_problem(SPEC), make_problem({**SPEC, "integrals": str(tmp_path)})
    assert there.meta["E_FCI"] == pytest.approx(here.meta["E_FCI"] + 1.0, abs=1e-12)
    assert there.fermionic() == here.fermionic()


def test_a_missing_file_is_named(tmp_path):
    with pytest.raises(FileNotFoundError, match="no stored integrals of H2"):
        make_problem({**SPEC, "integrals": str(tmp_path)})
