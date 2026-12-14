"""Make the shared `common` package importable and define this task's folders."""
import sys
from pathlib import Path

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK.parent))
OUT, VIS = TASK / "outputs", TASK / "visuals"
OUT.mkdir(exist_ok=True)
VIS.mkdir(exist_ok=True)
