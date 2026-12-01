"""B2 (EXPLORATORY, X15): run a repo script with the B2 units registered (scripts/b/b2_patch.apply()).
Usage: python scripts/b/b2_exec.py <script.py> [args...]"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "src")); sys.path.insert(0, str(HERE.parent))
import b2_patch  # noqa: E402

b2_patch.apply()
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
