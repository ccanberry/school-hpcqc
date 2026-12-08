import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
PILOT = os.environ.get("HPCQC_PILOT", "/mnt/c/Users/krono/Desktop/TUM/Thesis/experiments/pilot")
