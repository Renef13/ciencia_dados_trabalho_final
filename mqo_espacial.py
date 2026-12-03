"""Preditores espaciais e regressão por mínimos quadrados."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from modelo_mqo import design_matrix, fit_centers


EARTH_KM = 6371.0088
CITIES = {
    "sf": (37.7749, -122.4194), "la": (34.0522, -118.2437),
    "sd": (32.7157, -117.1611), "sj": (37.3382, -121.8863),
    "sacramento": (38.5816, -121.4944), "fresno": (36.7378, -119.7871),
}


def radians(frame):
    return np.deg2rad(frame[["Latitude", "Longitude"]].to_numpy())


def neighbor_indices(x_train, x_eval, maximum):
    """Encontra vizinhos no treino e exclui a própria linha por posição."""
    if not x_train.index.is_unique or not x_eval.index.is_unique or not x_train.index.intersection(x_eval.index).empty:
        raise ValueError("Treino e avaliação exigem índices únicos e disjuntos.")
    coords = radians(x_train)
    tree = BallTree(coords, metric="haversine")
    fit_distance, fit_neighbors = tree.query(coords, k=maximum + 1)
    ranking = np.argsort(fit_neighbors == np.arange(len(coords))[:, None], axis=1, kind="stable")
    order = ranking[:, :maximum]
    eval_distance, eval_neighbors = tree.query(radians(x_eval), k=maximum)
    return (
        (np.take_along_axis(fit_neighbors, order, axis=1), EARTH_KM * np.take_along_axis(fit_distance, order, axis=1)),
        (eval_neighbors, EARTH_KM * eval_distance),
    )


def neighbor_features(x_train, y_train, x_eval, choices):
    """Cria atributos com os preços do treino."""
    targets = y_train.reindex(x_train.index).to_numpy()
    if not np.isfinite(targets).all() or (targets <= 0).any():
        raise ValueError("A vizinhança exige preços de treino positivos e alinhados.")
    (fit_neighbors, _), (eval_neighbors, _) = neighbor_indices(x_train, x_eval, max(choices))
    logged = np.log(targets)
    return {
        k: (logged[fit_neighbors[:, :k]].mean(axis=1), logged[eval_neighbors[:, :k]].mean(axis=1))
        for k in choices
    }


def household_counts(x):
    quotient = x["Population"] / x["AveOccup"]
    rounded = quotient.round()
    if not np.allclose(quotient, rounded, atol=1e-6, rtol=0) or not rounded.gt(0).all():
        raise ValueError("O número de domicílios não pôde ser reconstruído como inteiro positivo.")
    return rounded


def distance_features(x, coast_path=Path("data/ne_50m_coastline.geojson")):
    """Distâncias em km por Haversine; linha de costa amostrada a cada ~1 km."""
    coords = radians(x)
    features = {}
    for name, city in CITIES.items():
        tree = BallTree(np.deg2rad([city]), metric="haversine")
        features[f"log_dist_{name}"] = np.log1p(tree.query(coords, k=1)[0].ravel() * EARTH_KM)
    positions = []
    geojson = json.loads(coast_path.read_text(encoding="utf-8"))
    lower = np.array([-126, 30])
    upper = np.array([-110, 44])
    for feature in geojson["features"]:
        geometry = feature["geometry"]
        lines = [geometry["coordinates"]] if geometry["type"] == "LineString" else geometry["coordinates"]
        for line in lines:
            p = np.asarray(line, dtype=float)[:, :2]
            left, right = p[:-1], p[1:]
            in_window = ((np.maximum(left, right) >= lower) & (np.minimum(left, right) <= upper)).all(axis=1)
            for a, b in zip(left[in_window], right[in_window]):
                steps = max(1, int(np.ceil(np.max(np.abs(b - a)) / .008)))
                positions.append(np.linspace(a, b, steps + 1))
    coast = BallTree(np.deg2rad(np.concatenate(positions)[:, ::-1]), metric="haversine")
    features["log_dist_litoral"] = np.log1p(coast.query(coords, k=1)[0].ravel() * EARTH_KM)
    return pd.DataFrame(features, index=x.index)


def add_features(matrix, spatial, neighbor_price, distance_mode):
    additions = {}
    if neighbor_price is not None:
        additions["log_preco_vizinhos_treino"] = neighbor_price
    if distance_mode != "nenhuma":
        additions.update(spatial.drop(columns="log_dist_litoral").to_dict("series"))
    if distance_mode == "litoral":
        additions["log_dist_litoral"] = spatial["log_dist_litoral"]
    return pd.concat([matrix, pd.DataFrame(additions, index=matrix.index)], axis=1)


def make_designs(x_train, y_train, x_eval, spec, variant):
    centers = fit_centers(x_train, spec)
    base_train = design_matrix(x_train, spec, centers)
    base_eval = design_matrix(x_eval, spec, centers)
    k = variant["k"]
    fit_prices, eval_prices = (
        neighbor_features(x_train, y_train, x_eval, (k,))[k] if k else (None, None)
    )
    mode = variant["distancias"]
    geo_train = distance_features(x_train) if mode != "nenhuma" else None
    geo_eval = distance_features(x_eval) if mode != "nenhuma" else None
    matrices = (
        add_features(base_train, geo_train, fit_prices, mode),
        add_features(base_eval, geo_eval, eval_prices, mode),
    )
    if variant.get("blocos"):
        from vizinhanca_mqo import refinement_blocks

        extras = refinement_blocks(x_train, y_train, x_eval, matrices, variant["blocos"])
        return tuple(pd.concat([base, extra], axis=1) for base, extra in zip(matrices, extras))
    return matrices


