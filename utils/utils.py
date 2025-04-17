import yaml
from pathlib import Path
import os

def load_config(path):
    """Load a YAML config and return it as a dictionary."""
    return yaml.safe_load(Path(path).read_text())

def ensure_dir(path):
    """Ensure a directory exists, creating it if necessary."""
    # Convert relative path to absolute using the project root
    if str(path).startswith('..'):
        project_root = Path(__file__).parent.parent
        p = project_root / Path(str(path).lstrip('./')).resolve()
    else:
        p = Path(path)
    
    p.mkdir(parents=True, exist_ok=True)
    return p