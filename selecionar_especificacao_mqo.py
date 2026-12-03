"""Seleciona os termos do MQO exclusivamente por validação cruzada no treino."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

from modelo_mqo import SPECS, design_matrix, fit_centers


def main():
    df = pd.read_csv("data/california_housing.csv")
    y = df.pop("MedHouseVal")
    bins = pd.qcut(y, 10, labels=False, duplicates="drop")
    x_train, _, y_train, _, b_train, _ = train_test_split(
        df, y, bins, test_size=.2, stratify=bins, random_state=42,
    )
    cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=42)
    rows = []
    for fold, (fit, val) in enumerate(cv.split(x_train, b_train), start=1):
        x_fit, y_fit = x_train.iloc[fit], y_train.iloc[fit]
        x_val, y_val = x_train.iloc[val], y_train.iloc[val]
        centers_by_count = {}
        for name, spec in SPECS.items():
            count = spec["n_centers"]
            if count not in centers_by_count:
                centers_by_count[count] = fit_centers(x_fit, spec)
            centers = centers_by_count[count]
            model = sm.OLS(y_fit, design_matrix(x_fit, spec, centers)).fit()
            error = (model.predict(design_matrix(x_val, spec, centers)) - y_val).abs()
            relative = error / y_val
            rows.append({
                "especificacao": name, "fold": fold,
                "acerto_5_pct": relative.le(.05).mean(),
                "acerto_10_pct": relative.le(.10).mean(),
                "mae": error.mean(), "rmse": np.sqrt((error**2).mean()),
            })
        print(f"Fold {fold}/30", flush=True)
    results = Path("resultados")
    results.mkdir(exist_ok=True)
    folds = pd.DataFrame(rows)
    folds.to_csv(results / "09_selecao_mqo_folds.csv", index=False)
    ranking = (
        folds.groupby("especificacao")[["acerto_5_pct", "acerto_10_pct", "mae", "rmse"]]
        .mean().sort_values(["acerto_10_pct", "mae"], ascending=[False, True])
    )
    ranking.to_csv(results / "10_selecao_mqo_resumo.csv")
    chosen = ranking.index[0]
    (results / "11_especificacao_mqo.json").write_text(
        json.dumps({"especificacao": chosen, "folds": 10, "repeticoes": 3}, indent=2),
        encoding="utf-8",
    )
    print(ranking.to_string(), f"\nEspecificação selecionada: {chosen}")


if __name__ == "__main__":
    main()
