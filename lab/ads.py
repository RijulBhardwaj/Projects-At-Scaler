"""Ad targeting: user segmentation (PCA + K-Means) and whether segments separate CTR.

The notebook also fits an autoencoder (TensorFlow). That is omitted here to keep the
hub CPU-light; the K-Means-on-PCA route is the notebook's primary baseline.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .paths import ADS_CSV

CATS = ["gender", "device_type", "ad_position", "browsing_history", "time_of_day"]


def load(path=ADS_CSV) -> pd.DataFrame:
    """Drop exact duplicate rows; keep missing values visible as 'Unknown'."""
    raw = pd.read_csv(path)
    df = raw.drop_duplicates().reset_index(drop=True).drop(columns=["full_name"])
    df.attrs["raw_rows"] = len(raw)
    for c in CATS:
        df[c] = df[c].fillna("Unknown")
    return df


def quality_summary(raw: pd.DataFrame) -> dict:
    return {"rows_raw": len(raw), "duplicate_rows": int(raw.duplicated().sum()),
            "duplicate_ids": int(raw["id"].duplicated().sum()),
            "age_missing": float(raw["age"].isna().mean())}


class Encoder:
    """Median-impute + scale age, one-hot the categoricals (fit on given frame only)."""

    def fit(self, df: pd.DataFrame):
        self.age_median = float(df["age"].median())
        self.scaler = StandardScaler().fit(df[["age"]].fillna(self.age_median))
        self.oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(df[CATS])
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        age = self.scaler.transform(df[["age"]].fillna(self.age_median))
        return np.hstack([age, self.oh.transform(df[CATS])])


def silhouette_by_k(df: pd.DataFrame, ks=range(2, 9), seed=42) -> pd.DataFrame:
    X = Encoder().fit(df).transform(df)
    rows = []
    for k in ks:
        km = KMeans(k, n_init=3, random_state=seed).fit(X)
        rows.append({"k": k, "Silhouette": silhouette_score(X, km.labels_, sample_size=2000,
                                                            random_state=seed),
                     "Inertia": km.inertia_})
    return pd.DataFrame(rows)


@dataclass
class Segmentation:
    labels: np.ndarray
    coords: np.ndarray   # 2-D PCA projection for plotting
    silhouette: float
    k: int


def segment(df: pd.DataFrame, k: int, seed: int = 42) -> Segmentation:
    X = Encoder().fit(df).transform(df)
    km = KMeans(k, n_init=10, random_state=seed).fit(X)
    return Segmentation(km.labels_, PCA(2, random_state=seed).fit_transform(X),
                        float(silhouette_score(X, km.labels_, sample_size=3000, random_state=seed)), k)


def profile(df: pd.DataFrame, labels) -> pd.DataFrame:
    d = df.assign(segment=labels)
    rows = []
    for s, g in d.groupby("segment"):
        row = {"Segment": int(s), "Users": len(g), "CTR": g["click"].mean(),
               "Median age": g["age"].median()}
        for c in CATS:
            vc = g[c].value_counts(normalize=True)
            top = vc.drop("Unknown", errors="ignore")
            if len(top):
                row[c] = f"{top.index[0]} ({top.iloc[0]:.0%})"
        rows.append(row)
    return pd.DataFrame(rows)


def holdout_check(df: pd.DataFrame, k: int, seed: int = 42) -> dict:
    """Fit segments on 70% of users, then see whether CTR differences persist on the other 30%."""
    tr, te = train_test_split(df, test_size=0.3, random_state=seed, stratify=df["click"])
    enc = Encoder().fit(tr)
    km = KMeans(k, n_init=10, random_state=seed).fit(enc.transform(tr))
    tr_seg, te_seg = km.labels_, km.predict(enc.transform(te))
    ctr_tr = tr.groupby(tr_seg)["click"].mean()
    ctr_te = te.groupby(te_seg)["click"].mean()
    order = ctr_tr.sort_values(ascending=False).index
    top = list(order[: max(1, k // 2)])
    mask = np.isin(te_seg, top)
    rho = spearmanr(ctr_tr.loc[ctr_te.index], ctr_te).statistic if len(ctr_te) > 2 else float("nan")
    n_top, n = int(mask.sum()), len(te)
    p0 = te["click"].mean()
    se = float(np.sqrt(p0 * (1 - p0) / max(n_top, 1)))
    return {"overall_ctr": float(p0), "targeted_ctr": float(te.loc[mask, "click"].mean()),
            "targeted_share": n_top / n, "rank_corr": float(rho), "se_targeted": se,
            "ctr_train": ctr_tr, "ctr_test": ctr_te, "n_test": n}


def insights(df, labels, hold) -> list[str]:
    prof = profile(df, labels)
    spread = prof["CTR"].max() - prof["CTR"].min()
    out = [f"Overall CTR is **{df['click'].mean():.1%}**; segment CTRs span "
           f"**{prof['CTR'].min():.1%}-{prof['CTR'].max():.1%}** (a {spread * 100:.1f}-point spread)."]
    lift = hold["targeted_ctr"] - hold["overall_ctr"]
    out.append(f"Held-out check: targeting the top-ranked segments ({hold['targeted_share']:.0%} of "
               f"held-out users) gives CTR {hold['targeted_ctr']:.1%} vs {hold['overall_ctr']:.1%} "
               f"overall: **{lift * 100:+.1f} points** (standard error about "
               f"{hold['se_targeted'] * 100:.1f} points).")
    if np.isnan(hold["rank_corr"]):
        out.append("Use 3 or more segments to compare CTR rankings between training and held-out users.")
    else:
        out.append(f"Segment CTR rankings on training vs held-out users have Spearman rho "
                   f"**{hold['rank_corr']:+.2f}**; near zero or noisy means segments are descriptive, "
                   f"not yet a reliable targeting rule.")
    return out
