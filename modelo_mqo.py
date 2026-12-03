"""Construção reproduzível dos preditores da regressão California Housing."""

from itertools import product

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.cluster import KMeans


FIXED_CENTERS = (
    (32.75, -117.15), (34.05, -118.25), (33.75, -117.87), (34.42, -119.70),
    (36.74, -119.79), (37.34, -121.89), (37.77, -122.42), (38.58, -121.49),
)
SPECS = {
    "anterior": {"n_centers": 0, "width": .50, "housing": False},
    "geografia_48": {"n_centers": 48, "width": .32, "housing": False},
    "geografia_48_moradia": {"n_centers": 48, "width": .32, "housing": True},
    "geografia_96_moradia": {"n_centers": 96, "width": .22, "housing": True},
    "geografia_144_moradia": {"n_centers": 144, "width": .16, "housing": True},
}


def coordinates(frame):
    return frame[["Latitude", "Longitude"]].to_numpy() * [1., .80]


def fit_centers(frame, spec, seed=42):
    if spec["n_centers"] == 0:
        return np.asarray(FIXED_CENTERS) * [1., .8]
    return KMeans(
        n_clusters=spec["n_centers"], n_init=3, random_state=seed,
    ).fit(coordinates(frame)).cluster_centers_


def design_matrix(frame, spec, centers):
    x = frame.copy()
    log_columns = ("AveRooms", "AveBedrms", "Population", "AveOccup")
    for column in log_columns:
        x[column] = np.log1p(frame[column])
    x = x.rename(columns={name: f"log1p_{name}" for name in log_columns})
    income = frame["MedInc"] - 4
    latitude = frame["Latitude"] - 36
    longitude = frame["Longitude"] + 120
    x["MedInc"], x["Latitude"], x["Longitude"] = income, latitude, longitude
    x["MedInc_quadrado"] = income**2
    for i, j in product(range(4), repeat=2):
        if 2 <= i + j <= 3:
            x[f"Lat_{i}_Lon_{j}"] = latitude**i * longitude**j
    if spec["housing"]:
        age = (frame["HouseAge"] - 30) / 10
        rooms = x["log1p_AveRooms"] - 1.8
        bedrooms = x["log1p_AveBedrms"] - .7
        occupancy = x["log1p_AveOccup"] - 1.4
        x["idade_quadrada"] = age**2
        x["renda_idade"] = income * age
        x["renda_ocupacao"] = income * occupancy
        x["comodos_quadrado"] = rooms**2
        x["dormitorios_quadrado"] = bedrooms**2
        x["ocupacao_quadrada"] = occupancy**2
        x["comodos_dormitorios"] = rooms * bedrooms
    delta = coordinates(frame)[:, None, :] - centers[None, :, :]
    squared_distance = np.sum(delta**2, axis=2)
    exponent = (
        -np.sqrt(squared_distance) / spec["width"]
        if spec["n_centers"] else -squared_distance / (2 * spec["width"]**2)
    )
    regional = pd.DataFrame(
        np.exp(exponent), index=frame.index,
        columns=[f"espacial_{i:03}" for i in range(1, len(centers) + 1)],
    )
    return sm.add_constant(pd.concat([x, regional], axis=1), has_constant="add")
