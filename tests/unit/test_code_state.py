from hpcqc.experiments.logger import code_state, versions


def test_run_files_name_the_exact_program():
    c = code_state()
    assert len(c["source"]) == 12 and int(c["source"], 16) >= 0 and code_state() is c  # computed once per process
    assert versions()["source"] == c["source"]
