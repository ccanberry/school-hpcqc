import sys
import os
import jax.numpy as jnp

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from core.runner_tsp import run_tsp_from_config

def main():
    # Set JAX config to use GPU if available
    os.environ['JAX_PLATFORM_NAME'] = 'gpu'
    os.environ['JAX_ENABLE_X64'] = 'True'  # Enable 64-bit precision
    
    default_config = os.path.join(os.path.dirname(__file__), 'configs', 'default.yaml')
    if len(sys.argv) > 2:
        print("Usage: python run_tsp.py [config.yaml]")
        sys.exit(1)
    
    config_path = sys.argv[1] if len(sys.argv) == 2 else default_config
    run_tsp_from_config(config_path)

if __name__ == "__main__":
    main()
