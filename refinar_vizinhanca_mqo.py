"""Ablação pareada de refinamentos do MQO espacial nos 30 folds de treino."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

from modelo_mqo import SPECS, design_matrix, fit_centers
from mqo_espacial import add_features, distance_features, neighbor_features
from vizinhanca_mqo import BLOCKS, fit_log_ols, refinement_blocks


RESULTS = Path("resultados")
CANDIDATES = ("base", *BLOCKS, "cook")


def evaluate(a, b, y_fit, y_val, trim=False):
    if trim:
        coef, keep = fit_log_ols(a, y_fit, trim_cook=True)
        smear = np.exp(y_fit[keep] - a[keep] @ coef).mean()
    else:
        scale = np.linalg.norm(a, axis=0)
        scale[scale == 0] = 1.
        scaled = a / scale
        gram = scaled.T @ scaled
        try:
            if np.linalg.cond(gram) > 1e9:
                raise np.linalg.LinAlgError("Matriz mal condicionada.")
            coef = cho_solve(cho_factor(gram), scaled.T @ y_fit) / scale
        except np.linalg.LinAlgError:
            coef = np.linalg.lstsq(a, y_fit, rcond=None)[0]
        smear = np.exp(y_fit - a @ coef).mean()
    error = np.abs(np.exp(b @ coef) * smear - y_val)
    relative = error / y_val
    return {
        "acerto_10_pct": 100 * np.mean(relative <= .10),
        "mae_usd": 100_000 * error.mean(),
        "margem_90_pct": 100 * np.quantile(relative, .90, method="higher"),
    }


def summarize(raw, reference):
    pivot = raw.pivot(index="fold", columns="variante", values="acerto_10_pct")
    mean = raw.groupby("variante")[["acerto_10_pct", "mae_usd", "margem_90_pct"]].mean()
    delta = pivot.subtract(pivot[reference], axis=0)
    mean["ganho_pp"] = delta.mean()
    mean["ep_ingenuo_pp"] = delta.std(ddof=1) / np.sqrt(len(delta))
    # Folds repetidos dividem observações de treino. Não são 30 amostras independentes.
    mean["ep_corrigido_pp"] = delta.std(ddof=1) * np.sqrt(1 / len(delta) + 1 / 9)
    mean["ganho_maior_que_ep"] = mean["ganho_pp"] > mean["ep_corrigido_pp"]
    return mean.sort_values(["acerto_10_pct", "mae_usd"], ascending=[False, True])


def main():
    reference = json.loads((RESULTS / "14_especificacao_mqo_espacial.json").read_text(encoding="utf-8"))
    if not reference["log_alvo"] or not reference["k"]:
        raise ValueError("A ablação pressupõe a linha de base com log do alvo e vizinhança.")
    spec = SPECS[reference["base"]]
    data = pd.read_csv("data/california_housing.csv")
    y = data.pop("MedHouseVal")
    bins = pd.qcut(y, 10, labels=False, duplicates="drop")
    x, _, y, _, binned, _ = train_test_split(data, y, bins, test_size=.20, stratify=bins, random_state=42)
    geo = distance_features(x)
    cv = list(RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=42).split(x, binned))
    fold_cache = {}
    score_cache = {}

    def run(variants, stage):
        rows = []
        for fold, (fit, val) in enumerate(cv, 1):
            if fold not in fold_cache:
                xt, xv, yt, yv = x.iloc[fit], x.iloc[val], y.iloc[fit], y.iloc[val]
                centers = fit_centers(xt, spec)
                k = reference["k"]
                prices = neighbor_features(xt, yt, xv, (k,))[k]
                matrices = (
                    add_features(design_matrix(xt, spec, centers), geo.loc[xt.index], prices[0], reference["distancias"]),
                    add_features(design_matrix(xv, spec, centers), geo.loc[xv.index], prices[1], reference["distancias"]),
                )
                extra = refinement_blocks(xt, yt, xv, matrices, BLOCKS)
                fold_cache[fold] = (
                    matrices[0].to_numpy(), matrices[1].to_numpy(), extra,
                    np.log(yt.to_numpy()), yv.to_numpy(),
                )
            fit_matrix, val_matrix, extra, y_fit, y_val = fold_cache[fold]
            # Cada bloco corresponde às colunas que acrescenta a essa mesma linha de base.
            names = {
                "varios_k": ["log_vizinhos_k3", "log_vizinhos_k10", "log_vizinhos_k30"],
                "peso_distancia": ["log_vizinhos_ponderado"], "dispersao": ["dp_log_vizinhos"],
                "renda_vizinhos": ["renda_media_vizinhos"], "fracao_teto": ["fracao_vizinhos_teto"],
                "media_sem_teto": ["log_vizinhos_sem_teto"],
                "interacoes": ["vizinhos_x_renda", "vizinhos_x_litoral"],
                "curvatura": [f"log_vizinhos_segmento_{i}" for i in (1, 2, 3, 4)],
            }
            for name, (blocks, trim) in variants.items():
                key = (fold, blocks, trim)
                if key not in score_cache:
                    columns = [column for block in blocks for column in names[block]]
                    a, b = fit_matrix, val_matrix
                    if columns:
                        a = np.column_stack([a, extra[0][columns].to_numpy()])
                        b = np.column_stack([b, extra[1][columns].to_numpy()])
                    score_cache[key] = evaluate(a, b, y_fit, y_val, trim)
                rows.append({
                    "etapa": stage, "variante": name, "fold": fold,
                    **score_cache[key],
                })
            if fold % 5 == 0:
                print(f"{stage}: fold {fold}/30", flush=True)
        return pd.DataFrame(rows)

    variants = {name: ((name,) if name in BLOCKS else (), name == "cook") for name in CANDIDATES}
    raw = run(variants, "isolado")
    first = summarize(raw, "base")
    first.to_csv(RESULTS / "17_refinamento_mqo_resumo.csv")
    print(first.to_string(), flush=True)
    eligible = list(first.index[first["ganho_maior_que_ep"]])
    selected = eligible[0] if eligible else "base"
    blocks, trim = variants[selected]
    stage_tables = [raw]
    # Depois da triagem, só acumula mudanças se a adição isolada também superar o ruído.
    for name in eligible[1:]:
        new_blocks = blocks + variants[name][0]
        new_trim = trim or variants[name][1]
        cumulative = run({"atual": (blocks, trim), name: (new_blocks, new_trim)}, f"acrescentar_{name}")
        stage_tables.append(cumulative)
        decision = summarize(cumulative, "atual").loc[name]
        print(f"{name}: ganho {decision.ganho_pp:+.3f} pp; EP {decision.ep_corrigido_pp:.3f} pp", flush=True)
        if decision["ganho_maior_que_ep"]:
            blocks, trim = new_blocks, new_trim
    pd.concat(stage_tables, ignore_index=True).to_csv(RESULTS / "16_refinamento_mqo_folds.csv", index=False)
    reference.update({"blocos": list(blocks), "cook": trim, "criterio": "ganho > EP pareado corrigido"})
    (RESULTS / "18_especificacao_mqo_refinada.json").write_text(
        json.dumps(reference, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(f"Refinamentos escolhidos: {list(blocks)}; Cook: {trim}", flush=True)


if __name__ == "__main__":
    main()
