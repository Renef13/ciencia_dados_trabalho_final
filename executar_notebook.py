"""Executa o notebook pelo kernel Python e salva as saídas."""

from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main():
    path = Path(__file__).with_name("projeto_regressao.ipynb")
    notebook = nbformat.read(path, as_version=4)
    NotebookClient(notebook, timeout=300, kernel_name="python3").execute(cwd=str(path.parent))
    nbformat.validate(notebook)
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert all(cell.execution_count is not None for cell in code)
    assert not any(output.output_type == "error" for cell in code for output in cell.outputs)
    nbformat.write(notebook, path)
    print(f"{len(code)} células executadas pelo kernel Python e salvas no notebook.")


if __name__ == "__main__":
    main()
