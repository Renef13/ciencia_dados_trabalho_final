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
            "## 6. Teste final do MQO",
            "## 7. Conclusões",
        ):
            self.assertIn(required_section, source)

        for required_artifact in (
            "01_distribuicao_alvo.png",
            "02_preditores_vs_valor.png",
            "05_diagnosticos_mqo.png",
            "03_inferencia_mqo.csv",
            "04_resumo_mqo.csv",
            "06_diagnosticos_mqo.csv",
            "07_vif.csv",
            "02_validacao_reservada.csv",
        ):
            self.assertIn(required_artifact, source)

        self.assertEqual(source.count("sm.OLS("), 1)
        self.assertIn("make_designs(X_dev, y_dev, X_res, spec, selection)", source)
        self.assertIn("p90_erro_relativo_pct", source)
        self.assertIn("pct_erro_ate_50_mil_usd", source)
        self.assertIn("relative_error = absolute_error / y_res", source)
        self.assertIn("within_five_percent = relative_error.le(.05)", source)
        self.assertIn("within_ten_percent = relative_error.le(.10)", source)
        self.assertIn("het_white(residuals, white_design)", source)
        for removed in ("GridSearchCV", "RepeatedStratifiedKFold", "DummyRegressor", "anova_lm"):
            self.assertNotIn(removed, source)
