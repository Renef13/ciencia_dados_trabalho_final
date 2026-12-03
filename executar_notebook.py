"""Executor mínimo para o notebook no ambiente sem Jupyter/nbformat."""

from __future__ import annotations

import json
from pathlib import Path


notebook = json.loads(Path("projeto_regressao.ipynb").read_text(encoding="utf-8"))
scope = {"__name__": "__main__", "display": lambda value: None}
for number, cell in enumerate(notebook["cells"], start=1):
    if cell["cell_type"] == "code":
        print(f"Executando célula {number}...")
        exec(compile(cell["source"], f"projeto_regressao.ipynb:célula-{number}", "exec"), scope)
