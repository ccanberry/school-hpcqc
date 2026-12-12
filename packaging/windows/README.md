# Windows installer (Inno Setup)

`build_installer.sh` turns the repository into `dist/hpcqc-lab-setup-<version>.exe`, a per-user installer
(no administrator rights) of the experiment suite with its browser GUI.

```bash
packaging/windows/build_installer.sh      # from WSL; needs uv, python3 + Pillow, Inno Setup 6 on Windows
```

| Step | What |
|---|---|
| wheel | `uv build --wheel`; the script checks that the GUI files and `gui/jobwrap.py` are inside |
| requirements | `uv export --frozen --no-dev` from `uv.lock`: the same pinned versions as the development environment |
| uv.exe | the Windows build of uv (Astral), cached in `.cache/` |
| data | `configs/`, `reports/generated/*.json` (the estimator's measurements), `data/instances`, the thesis bibliography (for the paper panel) |
| icon | `make_icon.py` (the GUI's favicon as a multi-size .ico) |
| ISCC | `hpcqc-lab.iss`, version from `pyproject.toml` |

## What the installer does

1. Copies uv, the wheel, the requirements, the data and the launchers to `%LOCALAPPDATA%\Programs\hpcqc-lab`.
2. Asks whether to install the GPU engine (CuPy for CUDA 12); ticked when `nvidia-smi` finds a GPU.
3. Runs `setup_env.cmd`: uv downloads Python 3.11 into `{app}\python`, creates `{app}\venv`, installs the pinned
   packages and the wheel (internet needed, about 1 GB), checks that `hpcqc` imports, and writes `install.log`.
4. Start-menu entries: **hpcqc lab** (`hpcqc-lab.cmd`: GUI server + browser), **hpcqc terminal** (command line),
   **Experiments folder**. Optional desktop shortcut.

Experiments, configs and results live in `%USERPROFILE%\hpcqc-lab` (`HPCQC_ROOT`; an installed copy without a
`pyproject.toml` next to the package defaults to `~/hpcqc-lab`, see `src/hpcqc/paths.py`). The launchers copy the
default data there when it is missing or newer, so your own edits are kept. Uninstalling removes the program,
the Python and the environment, and keeps the experiments folder.

## Windows specifics in the code

- GUI jobs start through `python -m hpcqc.gui.jobwrap` as detached processes (Linux: `setsid --fork sh -c`), so a
  server restart does not end a run; liveness is checked with psutil, Stop uses `taskkill /T`.
- Parallel runs and the DLA worker use the `spawn` start method where `fork` does not exist.
- Family 4 adapters (official codes of RL-QAS, GQE, QuantumNAS, ...) are set up with Linux shell scripts and are
  not part of the installer.

## Silent install (testing, deployment)

```
hpcqc-lab-setup-<version>.exe /VERYSILENT /SUPPRESSMSGBOXES /DIR="C:\path\to\hpcqc-lab" /LOG="setup.log"
```
