"""Ablação em 30 folds de treino, com escolha do MQO antes do teste."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

from modelo_mqo import SPECS, design_matrix, fit_centers
from mqo_espacial import add_features, distance_features, household_counts, neighbor_features


VARIANTS = {
    "01_linha_base": (0, False, False, "nenhuma"),
    "02_vizinhos_k10": (10, False, False, "nenhuma"),
    "03_vizinhos_k10_wls": (10, True, False, "nenhuma"),
    "04_vizinhos_k10_wls_log": (10, True, True, "nenhuma"),
    "05_vizinhos_k10_log": (10, False, True, "nenhuma"),
    "06_vizinhos_k10_log_cidades": (10, False, True, "cidades"),
    "07_vizinhos_k10_log_litoral": (10, False, True, "litoral"),
    "08_vizinhos_k10_litoral": (10, False, False, "litoral"),
    "09_vizinhos_k5_litoral": (5, False, False, "litoral"),
    "10_vizinhos_k20_litoral": (20, False, False, "litoral"),
    "11_vizinhos_k5_log_litoral": (5, False, True, "litoral"),
    "12_vizinhos_k20_log_litoral": (20, False, True, "litoral"),
    "13_wls_log_litoral_k10": (10, True, True, "litoral"),
    "14_vizinhos_k5": (5, False, False, "nenhuma"),
    "15_vizinhos_k20": (20, False, False, "nenhuma"),
}


def scored(y_fit, a, b, y_val, weights, log_target):
    response = np.log(y_fit) if log_target else y_fit
    # Solução de mínimos quadrados. Para WLS, multiplicamos cada linha pela raiz do peso.
    if weights is None:
        coef = np.linalg.lstsq(a, response, rcond=None)[0]
    else:
        root = np.sqrt(weights.to_numpy())
        coef = np.linalg.lstsq(a * root[:, None], response * root, rcond=None)[0]
    pred = b @ coef
    if log_target:
        pred = np.exp(pred) * np.average(np.exp(response - a @ coef), weights=weights)
    error = np.abs(pred - y_val)
    relative = error / y_val
    return {
        "acerto_10_pct": float(np.mean(relative <= .10)),
        "mae_usd": float(error.mean() * 100_000),
        "margem_90_pct": float(np.quantile(relative, .90, method="higher") * 100),
    }


def main():
    result = Path("resultados")
    prior = json.loads((result / "11_especificacao_mqo.json").read_text(encoding="utf-8"))
    spec = SPECS[prior["especificacao"]]
    data = pd.read_csv("data/california_housing.csv")
    y = data.pop("MedHouseVal")
    bins = pd.qcut(y, 10, labels=False, duplicates="drop")
    x, _, y, _, b, _ = train_test_split(data, y, bins, test_size=.20, stratify=bins, random_state=42)
    spatial = distance_features(x)
    households = household_counts(x)
    print(f"{len(households)} contagens de domicílios recuperadas no treino.", flush=True)
    cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=42)
    metrics = []
    for fold, (train, val) in enumerate(cv.split(x, b), start=1):
        xt, xv, yt, yv = x.iloc[train], x.iloc[val], y.iloc[train], y.iloc[val]
        centers = fit_centers(xt, spec)
        a, b = design_matrix(xt, spec, centers), design_matrix(xv, spec, centers)
        neighbors = neighbor_features(xt, yt, xv, (5, 10, 20))
        designs = {}
        for name, (k, weighted, log_target, distance) in VARIANTS.items():
            if (k, distance) not in designs:
                a_neighbor, b_neighbor = neighbors.get(k, (None, None))
                designs[k, distance] = (
                    add_features(a, spatial.loc[xt.index], a_neighbor, distance).to_numpy(),
                    add_features(b, spatial.loc[xv.index], b_neighbor, distance).to_numpy(),
                )
            scores = scored(
                yt.to_numpy(), *designs[k, distance], yv.to_numpy(),
                households.loc[xt.index] if weighted else None, log_target,
            )
            metrics.append({"variante": name, "fold": fold, **scores})
        print(f"Fold {fold}/30", flush=True)
    rows = pd.DataFrame(metrics)
    rows.to_csv(result / "12_ablacao_mqo_folds.csv", index=False)
    table = rows.groupby("variante", sort=False)[["acerto_10_pct", "mae_usd", "margem_90_pct"]].mean()
    table["metodo"] = ["WLS" if VARIANTS[name][1] else "MQO" for name in table.index]
    table.to_csv(result / "13_ablacao_mqo_resumo.csv")
    selected = table.query("metodo == 'MQO'").sort_values(
        ["acerto_10_pct", "mae_usd"], ascending=[False, True],
    ).index[0]
    k, _, log_target, distance = VARIANTS[selected]
    (result / "14_especificacao_mqo_espacial.json").write_text(json.dumps({
        "variante": selected, "k": k, "log_alvo": log_target, "distancias": distance,
        "folds": 10, "repeticoes": 3, "base": prior["especificacao"],
    }, indent=2), encoding="utf-8")
    print(table.to_string(), f"\nMQO selecionado: {selected}", flush=True)


if __name__ == "__main__":
    main()
