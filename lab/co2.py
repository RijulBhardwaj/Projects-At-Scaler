"""CO2 emissions: explorer statistics and a held-out regression model.

Mirrors the notebook (dedupe, drop the three collinear fuel columns, 80/20 split,
Linear/Ridge/Lasso/Random Forest) with one deliberate change: the high-cardinality
``Model`` column is dropped so the predictor generalises to designs, not rows.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .paths import CO2_CSV

TARGET = "CO2 Emissions(g/km)"
ENGINE = "Engine Size(L)"
FUEL_COMB = "Fuel Consumption Comb (L/100 km)"
COLLINEAR = ["Fuel Consumption City (L/100 km)", "Fuel Consumption Hwy (L/100 km)",
             "Fuel Consumption Comb (mpg)"]
FUEL_NAMES = {"Z": "Premium gasoline", "X": "Regular gasoline", "D": "Diesel",
              "E": "Ethanol (E85)", "N": "Natural gas"}
CAT_FEATURES = ["Make", "Vehicle Class", "Transmission", "Fuel Type"]


def load(path=CO2_CSV) -> pd.DataFrame:
    """Read the CSV and drop exact duplicate rows (as the notebook does)."""
    df = pd.read_csv(path).drop_duplicates().reset_index(drop=True)
    df["Fuel Name"] = df["Fuel Type"].map(FUEL_NAMES).fillna(df["Fuel Type"])
    return df


def apply_filters(df, makes=None, classes=None, fuels=None, engine=None, cylinders=None):
    m = pd.Series(True, index=df.index)
    if makes:
        m &= df["Make"].isin(makes)
    if classes:
        m &= df["Vehicle Class"].isin(classes)
    if fuels:
        m &= df["Fuel Type"].isin(fuels)
    if engine:
        m &= df[ENGINE].between(*engine)
    if cylinders:
        m &= df["Cylinders"].isin(cylinders)
    return df[m]


def vif_table(df: pd.DataFrame) -> pd.DataFrame:
    """Variance inflation factor of each numeric predictor (all fuel columns included)."""
    X = df.drop(columns=[TARGET]).select_dtypes("number")
    out = []
    for c in X.columns:
        others = X.drop(columns=c)
        r2 = LinearRegression().fit(others, X[c]).score(others, X[c])
        out.append((c, np.inf if r2 >= 1 else 1 / (1 - r2)))
    return pd.DataFrame(out, columns=["Feature", "VIF"]).sort_values("VIF", ascending=False)


def insights(df: pd.DataFrame) -> list[str]:
    """Headline findings computed from the (filtered) data."""
    if len(df) < 20:
        return ["Too few vehicles match the filters for stable statistics (need 20+)."]
    out = []
    by_fuel = df.groupby("Fuel Name")[TARGET].agg(["mean", "size"]).query("size >= 10")
    if len(by_fuel) >= 2:
        hi, lo = by_fuel["mean"].idxmax(), by_fuel["mean"].idxmin()
        out.append(f"**{hi}** vehicles average {by_fuel.loc[hi, 'mean']:.0f} g/km versus "
                   f"{by_fuel.loc[lo, 'mean']:.0f} g/km for **{lo}** "
                   f"({by_fuel.loc[hi, 'mean'] / by_fuel.loc[lo, 'mean'] - 1:+.0%}).")
    if df[ENGINE].nunique() > 2:
        slope = np.polyfit(df[ENGINE], df[TARGET], 1)[0]
        r = df[ENGINE].corr(df[TARGET])
        out.append(f"Each extra litre of engine size goes with about **{slope:+.0f} g/km** "
                   f"(correlation {r:.2f}) in the selected vehicles.")
    by_cls = df.groupby("Vehicle Class")[TARGET].agg(["mean", "size"]).query("size >= 10")
    if len(by_cls) >= 2:
        hi, lo = by_cls["mean"].idxmax(), by_cls["mean"].idxmin()
        out.append(f"Highest-emitting class: **{hi}** ({by_cls.loc[hi, 'mean']:.0f} g/km); "
                   f"lowest: **{lo}** ({by_cls.loc[lo, 'mean']:.0f} g/km).")
    return out


@dataclass
class Result:
    table: pd.DataFrame        # per-model CV R2 (train) and held-out test metrics
    best_name: str             # chosen by cross-validated R2 on the training split only
    pipeline: Pipeline         # best model, fitted on the training split
    y_test: pd.Series
    pred: np.ndarray
    importance: pd.DataFrame   # permutation importance on the test split, per raw column
    n_train: int
    n_test: int
    features: list[str]


def _make_models(n_trees: int):
    return {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.01),
        "Random Forest": RandomForestRegressor(n_estimators=n_trees, max_features=0.33,
                                              min_samples_leaf=2, random_state=42),
    }


def train(df: pd.DataFrame, use_fuel: bool = True, n_trees: int = 100) -> Result:
    """Fit all models on 80% of the data; report test metrics on the other 20%."""
    num = ["Engine Size(L)", "Cylinders"] + ([FUEL_COMB] if use_fuel else [])
    features = CAT_FEATURES + num
    X, y = df[features], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT_FEATURES),
    ])
    cv = KFold(3, shuffle=True, random_state=42)
    rows, fitted = [], {}
    for name, est in _make_models(n_trees).items():
        pipe = Pipeline([("pre", pre), ("model", est)])
        cv_r2 = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="r2").mean()
        pipe.fit(X_tr, y_tr)
        p = pipe.predict(X_te)
        rows.append({"Model": name, "CV R² (train)": cv_r2, "Test R²": r2_score(y_te, p),
                     "Test MAE (g/km)": mean_absolute_error(y_te, p),
                     "Test RMSE (g/km)": float(np.sqrt(mean_squared_error(y_te, p)))})
        fitted[name] = (pipe, p)
    table = pd.DataFrame(rows)
    best = table.loc[table["CV R² (train)"].idxmax(), "Model"]
    pipe, pred = fitted[best]
    imp = permutation_importance(pipe, X_te, y_te, n_repeats=3, random_state=42)
    importance = (pd.DataFrame({"Feature": features, "Importance (drop in R²)": imp.importances_mean})
                  .sort_values("Importance (drop in R²)", ascending=False))
    return Result(table, best, pipe, y_te, pred, importance, len(X_tr), len(X_te), features)


def predict(result: Result, **inputs) -> float:
    row = pd.DataFrame([{f: inputs[f] for f in result.features}])
    return float(result.pipeline.predict(row)[0])
