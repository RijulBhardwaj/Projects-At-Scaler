"""YouTube Shorts: engagement analytics and an honest pre-publication model.

The notebook scores 0.95 accuracy, but its features include likes/comments/shares/views,
which define the target (engagement rate = (likes+comments+shares)/views). This module
trains both that leaky variant and a pre-publication variant so the gap is measurable.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .paths import SHORTS_CSV

CLASSES = ["Low", "Medium", "High"]
PRE_NUM = ["duration_sec", "hashtags_count", "upload_hour", "is_peak_hour"]
PRE_CAT = ["category"]
LEAKY_EXTRA = ["views", "likes", "comments", "shares", "likes_per_sec", "comments_per_sec",
               "shares_per_sec", "log_views", "log_likes", "log_comments", "log_shares"]


def load(path=SHORTS_CSV) -> pd.DataFrame:
    df = pd.read_csv(path).drop_duplicates().reset_index(drop=True)
    df["engagement_rate"] = (df["likes"] + df["comments"] + df["shares"]) / df["views"]
    lo, hi = df["engagement_rate"].quantile([0.33, 0.66])
    df["performance"] = np.where(df["engagement_rate"] <= lo, "Low",
                                 np.where(df["engagement_rate"] <= hi, "Medium", "High"))
    df["is_peak_hour"] = df["upload_hour"].between(17, 21).astype(int)
    for c in ("likes", "comments", "shares"):
        df[f"{c}_per_sec"] = df[c] / df["duration_sec"]
    for c in ("views", "likes", "comments", "shares"):
        df[f"log_{c}"] = np.log1p(df[c])
    return df


def apply_filters(df, categories=None, duration=None, hours=None):
    m = pd.Series(True, index=df.index)
    if categories:
        m &= df["category"].isin(categories)
    if duration:
        m &= df["duration_sec"].between(*duration)
    if hours:
        m &= df["upload_hour"].between(*hours)
    return df[m]


def insights(df: pd.DataFrame) -> list[str]:
    if len(df) < 20:
        return ["Too few Shorts match the filters for stable statistics (need 20+)."]
    out = []
    cat = df.groupby("category")["engagement_rate"].agg(["median", "size"]).query("size >= 5")
    if len(cat) >= 2:
        hi, lo = cat["median"].idxmax(), cat["median"].idxmin()
        out.append(f"**{hi}** has the highest median engagement rate ({cat.loc[hi, 'median']:.1%}); "
                   f"**{lo}** the lowest ({cat.loc[lo, 'median']:.1%}).")
    peak = df[df["is_peak_hour"] == 1]["engagement_rate"]
    off = df[df["is_peak_hour"] == 0]["engagement_rate"]
    if len(peak) >= 5 and len(off) >= 5:
        out.append(f"Peak-hour uploads (17:00-21:59) have median engagement {peak.median():.1%} "
                   f"vs {off.median():.1%} off-peak (n={len(peak)} vs {len(off)}).")
    rho = df["duration_sec"].corr(df["engagement_rate"], method="spearman")
    out.append(f"Duration and engagement rate have Spearman correlation **{rho:+.2f}** "
               f"({'negligible' if abs(rho) < 0.1 else 'weak' if abs(rho) < 0.3 else 'notable'}).")
    return out


@dataclass
class Variant:
    name: str
    pipeline: Pipeline
    cv_f1: float
    test_acc: float
    test_f1: float
    test_auc: float
    baseline_acc: float
    n_test: int
    features: list[str]

    @property
    def acc_se(self) -> float:
        return float(np.sqrt(self.test_acc * (1 - self.test_acc) / self.n_test))


def _fit_variant(name, df, num, cat, model_name) -> Variant:
    feats = num + cat
    y = df["performance"].map({c: i for i, c in enumerate(CLASSES)})
    X_tr, X_te, y_tr, y_te = train_test_split(df[feats], y, test_size=0.2, stratify=y, random_state=42)
    pre = ColumnTransformer([("num", StandardScaler(), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    est = (RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
           if model_name == "Random Forest" else LogisticRegression(max_iter=2000))
    pipe = Pipeline([("pre", pre), ("model", est)])
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    cv_f1 = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="f1_macro").mean()
    pipe.fit(X_tr, y_tr)
    pred, proba = pipe.predict(X_te), pipe.predict_proba(X_te)
    return Variant(f"{name} · {model_name}", pipe, cv_f1, accuracy_score(y_te, pred),
                   f1_score(y_te, pred, average="macro"),
                   roc_auc_score(y_te, proba, multi_class="ovr"),
                   float(y_te.value_counts(normalize=True).max()), len(y_te), feats)


def train_all(df: pd.DataFrame) -> list[Variant]:
    """Pre-publication and leaky feature sets x Logistic Regression and Random Forest."""
    out = []
    for label, num in (("Pre-publication features", PRE_NUM),
                       ("Notebook features (leaky)", PRE_NUM + LEAKY_EXTRA)):
        for m in ("Logistic Regression", "Random Forest"):
            out.append(_fit_variant(label, df, num, PRE_CAT, m))
    return out


def best_pre_publication(variants: list[Variant]) -> Variant:
    pre = [v for v in variants if v.name.startswith("Pre-publication")]
    return max(pre, key=lambda v: v.cv_f1)  # chosen on train-split CV, not on test


def predict_proba(variant: Variant, **inputs) -> dict[str, float]:
    inputs["is_peak_hour"] = int(17 <= inputs["upload_hour"] <= 21)
    row = pd.DataFrame([{f: inputs[f] for f in variant.features}])
    p = variant.pipeline.predict_proba(row)[0]
    return dict(zip(CLASSES, p))
