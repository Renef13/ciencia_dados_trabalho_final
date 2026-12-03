"""Contrato mínimo do notebook de regressão California Housing."""

from __future__ import annotations

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "projeto_regressao.ipynb"


class NotebookRegressaoTest(unittest.TestCase):
    def test_notebook_tem_secoes_e_artefatos_planejados(self) -> None:
        """O notebook deve cobrir o fluxo inteiro sem produzir slides."""
        self.assertTrue(NOTEBOOK.exists(), "o notebook principal ainda não foi criado")

        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        source = "\n".join(
            "".join(cell.get("source", [])) for cell in notebook["cells"]
        )

        for required_section in (
            "## 1. Setup",
            "## 2. Cenário e dados",
            "## 3. Separação estratificada",
            "## 4. MQO com inferência estatística",
            "## 5. Diagnóstico",
            "## 6. Validação cruzada",
            "## 7. Validação final",
            "## 8. Conclusões",
        ):
            self.assertIn(required_section, source)

        for required_artifact in (
            "figuras/01_distribuicao_alvo.png",
            "figuras/05_diagnosticos_mqo.png",
            "figuras/07_cv_rmse_modelos.png",
            "resultados/01_resumo_modelos_cv.csv",
            "resultados/02_validacao_reservada.csv",
        ):
            self.assertIn(required_artifact, source)
