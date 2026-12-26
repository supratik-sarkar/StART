"""Run the code cells of a notebook without Jupyter."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

NOTEBOOKS = Path(__file__).resolve().parents[2] / "examples" / "notebooks"

# Stands in for the two Jupyter names the notebooks use.
_PRELUDE = """
import sys, types
def display(*items):
    for item in items:
        print(item)
_ipython = types.ModuleType("IPython.display")
_ipython.display, _ipython.Image = display, lambda filename: filename
sys.modules["IPython"] = types.ModuleType("IPython")
sys.modules["IPython"].get_ipython = lambda: None
sys.modules["IPython"].version_info = (8, 24)
sys.modules["IPython.display"] = _ipython
"""


def code_cells(name: str) -> str:
    notebook = json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))
    cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    return "\n".join("".join(c["source"]) for c in cells)


def run_notebook(name: str, folder: Path) -> str:
    """Run every code cell in one process inside ``folder`` and return what it printed."""
    script = folder / "notebook.py"
    script.write_text(_PRELUDE + code_cells(name), encoding="utf-8")
    done = subprocess.run(
        [sys.executable, str(script)],
        cwd=folder,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        capture_output=True,
        text=True,
        timeout=420,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout
