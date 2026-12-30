# Your experiments

One folder per experiment. `hpcqc gui` shows this folder on the page **Experiments** and runs what is in it. You add, rename and delete experiments here, in your
file browser; the page never changes these files.

```
experiments/
  00_example/
    README.md        what the experiment is about: question, expected outcome, result. The first heading is its title on the page
    configs/*.yaml   one file per set of runs (docs/configs.md)
    results/         written by the runs, one folder per config
    figures/         optional: pictures for the README
```

A config writes into its own experiment with this line: `output: {dir: "experiments/00_example/results/{name}"}`.

These three are only examples. Your own experiments go into a folder `experiments/` next to `src/` (git ignores it), or anywhere else: `hpcqc gui --experiments DIR`.
Methods of your own are plugins: GUI, *New experiment*, step 1, **Import a method** (docs/architecture.md).
