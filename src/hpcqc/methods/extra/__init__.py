"""Methods outside the catalogue. Every Python file in this folder and in plugins/methods/ is loaded with the
catalogue. It registers its methods with `hpcqc.methods.registry.add(name, PolicyClass, family, applies=...)`. After
that they work like all others: in configs, in the GUI, in the tables and in `hpcqc replay`.

Your own methods belong into plugins/methods/ (GUI: "Import a method", terminal: `hpcqc import-method FILE`).
docs/architecture.md: the hooks of a policy."""

from hpcqc import paths

__path__ += paths.plugin_path(__name__)
