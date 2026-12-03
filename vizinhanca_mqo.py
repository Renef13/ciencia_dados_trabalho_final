"""Refinamentos espaciais calculados com origem restrita ao fold de treino."""

import numpy as np
import pandas as pd

from mqo_espacial import neighbor_indices


BLOCKS = (
    "varios_k", "peso_distancia", "dispersao", "renda_vizinhos",
    "fracao_teto", "media_sem_teto", "interacoes", "curvatura",
)
PRICE_CAP = 5.00001
COOK_FRACTION = .005


def refinement_blocks(x_train, y_train, x_eval, matrices, blocks):
    """Um bloco por hipótese: atributos idênticos para treino e avaliação."""
    target = y_train.reindex(x_train.index).to_numpy()
    prices = np.log(target)
    incomes = x_train["MedInc"].to_numpy()
    cap = target >= PRICE_CAP
    fallback = prices[~cap].mean() if (~cap).any() else prices.mean()
    outputs = []
    for (indices, km), base in zip(neighbor_indices(x_train, x_eval, 30), matrices):
        p = prices[indices]
        is_capped = cap[indices]
        loc = base["log_preco_vizinhos_treino"].to_numpy() - np.log(2.)
        cols = {}
        if "varios_k" in blocks:
            for k in (3, 10, 30):
                cols[f"log_vizinhos_k{k}"] = p[:, :k].mean(axis=1)
        if "peso_distancia" in blocks:
            # A distância mínima evita pesos infinitos em coordenadas iguais.
            weights = 1 / np.maximum(km[:, :10], .25)
            cols["log_vizinhos_ponderado"] = np.average(p[:, :10], weights=weights, axis=1)
        if "dispersao" in blocks:
            cols["dp_log_vizinhos"] = p[:, :10].std(axis=1)
        if "renda_vizinhos" in blocks:
            cols["renda_media_vizinhos"] = incomes[indices[:, :10]].mean(axis=1)
        if "fracao_teto" in blocks:
            cols["fracao_vizinhos_teto"] = is_capped[:, :10].mean(axis=1)
        if "media_sem_teto" in blocks:
            known = ~is_capped[:, :10]
            count = known.sum(axis=1)
            cols["log_vizinhos_sem_teto"] = np.divide(
                (p[:, :10] * known).sum(axis=1), count,
                out=np.full(len(p), fallback), where=count > 0,
            )
        if "interacoes" in blocks:
            cols["vizinhos_x_renda"] = loc * base["MedInc"].to_numpy()
            cols["vizinhos_x_litoral"] = loc * (base["log_dist_litoral"].to_numpy() - 4)
        if "curvatura" in blocks:
            for value in (1., 2., 3., 4.):
                cols[f"log_vizinhos_segmento_{int(value)}"] = np.maximum(loc - np.log(value / 2), 0.)
        outputs.append(pd.DataFrame(cols, index=base.index))
    return tuple(outputs)


def fit_log_ols(a, y, trim_cook=False):
    """MQO em log. Cook opcional remove até 0,5% do treino e refaz o ajuste."""
    if trim_cook:
        q, r = np.linalg.qr(a, mode="reduced")
        beta = np.linalg.lstsq(r, q.T @ y, rcond=None)[0]
        residual = y - a @ beta
        leverage = np.minimum(np.sum(q**2, axis=1), 1 - 1e-10)
        p = a.shape[1]
        mse = np.sum(residual**2) / (len(y) - p)
        cook = residual**2 * leverage / (p * mse * (1 - leverage)**2)
        removed = max(1, int(np.floor(len(y) * COOK_FRACTION)))
        keep = np.ones(len(y), dtype=bool)
        keep[np.argpartition(cook, -removed)[-removed:]] = False
    else:
        keep = np.ones(len(y), dtype=bool)
    coef = np.linalg.lstsq(a[keep], y[keep], rcond=None)[0]
    return coef, keep
