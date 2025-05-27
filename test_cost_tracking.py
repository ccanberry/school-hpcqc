#!/usr/bin/env python3
"""
Test script to demonstrate the improved cost tracking in QAOA.
This will show the difference between final cost and best cost.
"""

import sys
import os
import matplotlib.pyplot as plt

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))

from core.runner_maxcut import run_maxcut_from_config
from hpcqc.utils.utils import load_config

def test_cost_tracking():
    """
    Run a small MaxCut example to demonstrate cost tracking.
    """
    print("="*60)
    print("QAOA COST TRACKING DEMONSTRATION")
    print("="*60)
    
    # Use the default config but modify for demonstration
    config_path = "benchmarks/maxcut/configs/default.yaml"
    
    print(f"Running MaxCut QAOA with improved cost tracking...")
    print(f"Config: {config_path}")
    print(f"Watch for 'Best cost' vs 'Final cost' in the output!")
    print("-" * 60)
    
    try:
        run_maxcut_from_config(config_path)
        print("\n" + "="*60)
        print("✅ Test completed successfully!")
        print("Check the generated plots - they now show:")
        print("  • Cost progression over epochs")
        print("  • Best cost achieved (red dashed line)")
        print("  • Epoch where best cost was found (red dot)")
        print("  • Comparison between best and final costs")
        print("="*60)
        
    except Exception as e:
        print(f"❌ Error during test: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_cost_tracking()
