"""Shared paths for the thesis scripts (E0-E2)."""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
RESULTS = os.path.join(ROOT, "results", "thesis")
GEN = os.path.join(ROOT, "reports", "thesis")
