"""Country segmentation: scaling + PCA + K-Means / hierarchical / DBSCAN."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from .paths import COUNTRY_CSV

FEATURES = ["child_mort", "exports", "health", "imports", "income", "inflation",
            "life_expec", "total_fer", "gdpp"]
LABELS = {"child_mort": "Child mortality (per 1,000 births)", "exports": "Exports (% of GDP)",
          "health": "Health spend (% of GDP)", "imports": "Imports (% of GDP)",
          "income": "Net income per person (USD)", "inflation": "Inflation (%)",
          "life_expec": "Life expectancy (years)", "total_fer": "Fertility (births per woman)",
          "gdpp": "GDP per capita (USD)"}


def load(path=COUNTRY_CSV) -> pd.DataFrame:
    return pd.read_csv(path)


def unscaled_variance_share(df: pd.DataFrame) -> pd.Series:
    """Share of total raw variance per feature: shows why scaling is required."""
    v = df[FEATURES].var()
    return (v / v.sum()).sort_values(ascending=False)


@dataclass
class Fit:
    X_red: np.ndarray
    n_components: int
    sil_by_k: pd.DataFrame
    best_k: int
    explained: np.ndarray


def prepare(df: pd.DataFrame, var_target: float = 0.90) -> Fit:
    Xs = StandardScaler().fit_transform(df[FEATURES])
    full = PCA().fit(Xs)
    n = int(np.argmax(np.cumsum(full.explained_variance_ratio_) >= var_target) + 1)
    X_red = PCA(n_components=n, random_state=42).fit_transform(Xs)
    rows = []
    for k in range(2, 11):
        lab = KMeans(k, n_init=10, random_state=42).fit_predict(X_red)
        rows.append({"k": k, "Silhouette": silhouette_score(X_red, lab)})
    sil = pd.DataFrame(rows)
    return Fit(X_red, n, sil, int(sil.loc[sil["Silhouette"].idxmax(), "k"]), full.explained_variance_ratio_)


def cluster(fit: Fit, method: str, k: int) -> np.ndarray:
    X = fit.X_red
    if method == "K-Means":
        return KMeans(k, n_init=10, random_state=42).fit_predict(X)
    if method == "Hierarchical (Ward)":
        return AgglomerativeClustering(n_clusters=k).fit_predict(X)
    if method == "DBSCAN":
        return DBSCAN(eps=1.2, min_samples=5).fit_predict(X)
    raise ValueError(method)


def metrics(X: np.ndarray, labels: np.ndarray) -> dict | None:
    """Internal validity indices (in-sample: clustering has no held-out set). Noise excluded."""
    m = labels != -1
    if len(set(labels[m])) < 2:
        return None
    return {"Silhouette": silhouette_score(X[m], labels[m]),
            "Davies-Bouldin": davies_bouldin_score(X[m], labels[m]),
            "Calinski-Harabasz": calinski_harabasz_score(X[m], labels[m]),
            "Clusters": len(set(labels[m])), "Noise points": int((~m).sum())}


def tier_names(df: pd.DataFrame, labels: np.ndarray) -> dict[int, str]:
    """Name clusters by mean GDP per capita so labels are comparable across runs."""
    means = df.assign(c=labels)[lambda d: d.c != -1].groupby("c")["gdpp"].mean().sort_values()
    names = {}
    for rank, (c, _) in enumerate(means.items()):
        tag = ("lowest GDP/cap" if rank == 0 else
               "highest GDP/cap" if rank == len(means) - 1 else "mid GDP/cap")
        names[int(c)] = f"Cluster {c} ({tag})"
    names[-1] = "Outlier (DBSCAN noise)"
    return names


def profile(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    return df.assign(cluster=labels).groupby("cluster")[FEATURES].mean().round(1)


def insights(df: pd.DataFrame, labels: np.ndarray) -> list[str]:
    names = tier_names(df, labels)
    d = df.assign(cluster=labels)
    d = d[d.cluster != -1]
    if d.cluster.nunique() < 2:
        return ["Only one cluster found; pick another method or k."]
    prof = d.groupby("cluster")[["gdpp", "child_mort", "life_expec"]].mean()
    low = prof["gdpp"].idxmin()
    n_low = int((d.cluster == low).sum())
    need = d[d.cluster == low].sort_values("child_mort", ascending=False)
    top3 = ", ".join(need["country"].head(3))
    high = prof["gdpp"].idxmax()
    return [
        f"**{n_low} countries** fall in the {names[int(low)]} group: average GDP per capita "
        f"${prof.loc[low, 'gdpp']:,.0f}, child mortality {prof.loc[low, 'child_mort']:.0f} per 1,000, "
        f"life expectancy {prof.loc[low, 'life_expec']:.1f} years.",
        f"Highest child mortality inside that group: **{top3}**.",
        f"The gap to the {names[int(high)]} group is {prof.loc[high, 'gdpp'] / prof.loc[low, 'gdpp']:.0f}x "
        f"in GDP per capita and {prof.loc[high, 'life_expec'] - prof.loc[low, 'life_expec']:.1f} years "
        f"in life expectancy.",
    ]
