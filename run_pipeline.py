from __future__ import annotations

from pathlib import Path
import traceback

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor


ROOT = Path(__file__).resolve().parent
NOTEBOOK_DIR = ROOT / "ambulance_zoning"
PIPELINE_NOTEBOOKS = [
    NOTEBOOK_DIR / "eda.ipynb",
    NOTEBOOK_DIR / "demand_model.ipynb",
    NOTEBOOK_DIR / "optimization.ipynb",
    NOTEBOOK_DIR / "simulation.ipynb",
]


def run_notebook(path: Path, timeout_seconds: int = 1800) -> None:
    with path.open("r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)
    ep = ExecutePreprocessor(timeout=timeout_seconds, kernel_name="python3")
    ep.preprocess(nb, {"metadata": {"path": str(ROOT)}})
    with path.open("w", encoding="utf-8") as f:
        nbformat.write(nb, f)

if __name__ == "__main__":
    print("Running notebook pipeline...")
    for nb_path in PIPELINE_NOTEBOOKS:
        if not nb_path.exists():
            raise FileNotFoundError(f"Missing required notebook: {nb_path}")
        print(f"- Executing {nb_path.name}")
        try:
            run_notebook(nb_path)
        except Exception:
            print(f"Notebook failed: {nb_path.name}")
            traceback.print_exc()
            raise
    print("Notebook pipeline completed.")

