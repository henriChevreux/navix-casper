"""Put the repository root (for models/) and the NAVIX task on the path, as the task's entry points do."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for d in (ROOT, ROOT / "tasks" / "navix", Path(__file__).resolve().parent):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
