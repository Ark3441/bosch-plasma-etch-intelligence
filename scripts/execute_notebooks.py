"""Execute simple Python notebooks without requiring Jupyter in the build runtime.

This project deliberately uses plain Python code cells (no magics or async), so
the lightweight executor can validate cells and embed stdout and PNG figures.
Users can open and rerun the resulting notebooks normally in JupyterLab.
"""

from __future__ import annotations

import base64
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import traceback


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"


def execute(path: Path) -> None:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    namespace = {"__name__": "__main__"}
    execution_count = 0
    old_cwd = Path.cwd()
    os.chdir(PROJECT_ROOT)
    try:
        for cell in notebook["cells"]:
            if cell.get("cell_type") != "code":
                continue
            execution_count += 1
            cell["execution_count"] = execution_count
            cell["outputs"] = []
            stdout = io.StringIO()
            stderr = io.StringIO()
            source = cell.get("source", "")
            try:
                with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                    exec(compile(source, f"{path.name}:cell-{execution_count}", "exec"), namespace)
                for name, stream_name in ((stdout.getvalue(), "stdout"), (stderr.getvalue(), "stderr")):
                    if name:
                        cell["outputs"].append({"name": stream_name, "output_type": "stream", "text": name})

                if "matplotlib.pyplot" in sys.modules:
                    import matplotlib.pyplot as plt

                    for figure_number in plt.get_fignums():
                        figure = plt.figure(figure_number)
                        buffer = io.BytesIO()
                        figure.savefig(buffer, format="png", dpi=120, bbox_inches="tight")
                        cell["outputs"].append(
                            {
                                "data": {"image/png": base64.b64encode(buffer.getvalue()).decode("ascii")},
                                "metadata": {},
                                "output_type": "display_data",
                            }
                        )
                    plt.close("all")
            except Exception as exc:
                captured = stdout.getvalue() + stderr.getvalue()
                if captured:
                    cell["outputs"].append({"name": "stdout", "output_type": "stream", "text": captured})
                trace = traceback.format_exc().splitlines()
                cell["outputs"].append(
                    {
                        "ename": type(exc).__name__,
                        "evalue": str(exc),
                        "output_type": "error",
                        "traceback": trace,
                    }
                )
                path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
                raise RuntimeError(f"Notebook failed: {path.name}, cell {execution_count}") from exc
    finally:
        os.chdir(old_cwd)

    notebook["metadata"]["execution"] = {"status": "PASS", "executor": "project lightweight validator"}
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[PASS] {path.name} ({execution_count} code cells)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pattern",
        action="append",
        help="Notebook glob; repeat for multiple ranges. Default: [0-9][0-9]_*.ipynb",
    )
    args = parser.parse_args()
    patterns = args.pattern or ["[0-9][0-9]_*.ipynb"]
    paths = sorted({path for pattern in patterns for path in NOTEBOOK_DIR.glob(pattern)})
    for path in paths:
        execute(path)


if __name__ == "__main__":
    main()
