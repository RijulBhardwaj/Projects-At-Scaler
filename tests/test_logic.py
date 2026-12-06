import numpy as np
import pandas as pd
import pytest

from lab import ads, catalog, co2, countries, ipl, shorts
from lab.paths import github_link

from .helpers import fake_ipl_raw

RUNTIME = {"ipl", "amazon", "rag", "plates", "sales"}


# ----------------------------------------------------------------- catalog
def test_catalog_files_exist():
    assert len(catalog.CASES) == 10
    for c in catalog.CASES:
        assert c.folder_path.exists(), c.folder
        assert (c.folder_path / c.notebook).exists(), c.notebook
        for f in c.extra_files:
            assert (c.folder_path / f).exists(), f


def test_interactive_cases_have_data_or_runtime_source():
    for c in catalog.CASES:
        if c.interactive and c.slug not in RUNTIME:
            assert c.data_ok, c.slug


def test_github_link_is_quoted():
    link = github_link(catalog.BY_SLUG["co2"].folder_path / "CO2_Emissions.csv")
    assert link.startswith("https://github.com/") and " " not in link


# --------------------------------------------------------------------- co2
@pytest.fixture(scope="module")
def co2_df():
    return co2.load()


def test_co2_load_dedupes(co2_df):
    assert not co2_df.duplicated().any()
    assert 6000 < len(co2_df) < 7385


def test_co2_filters_and_insights(co2_df):
    f = co2.apply_filters(co2_df, makes=["TOYOTA"], engine=(1.0, 3.0))
    assert len(f) and (f["Make"] == "TOYOTA").all() and f[co2.ENGINE].between(1, 3).all()
    assert len(co2.insights(co2_df)) == 3
    assert "Too few" in co2.insights(co2_df.head(5))[0]


def test_vif_flags_fuel_columns(co2_df):
    v = co2.vif_table(co2_df).set_index("Feature")["VIF"]
    assert v[co2.FUEL_COMB] > 100 and v["Engine Size(L)"] < 20


def test_co2_train_heldout_metrics(co2_df):
    sub = co2_df.sample(1500, random_state=1)
    res = co2.train(sub, use_fuel=True, n_trees=20)
    assert res.n_train + res.n_test == 1500
    assert res.table["Test R²"].max() > 0.95
    assert res.best_name in set(res.table["Model"])
    p = co2.predict(res, **{c: sub.iloc[0][c] for c in res.features})
    assert abs(p - sub.iloc[0][co2.TARGET]) < 60


# ------------------------------------------------------------------ shorts
def test_shorts_target_tertiles_and_leakage():
    df = shorts.load()
    assert set(df.performance) == {"Low", "Medium", "High"}
    assert df.performance.value_counts().min() > 80
    vs = shorts.train_all(df)
    pre = shorts.best_pre_publication(vs)
    leaky = max((v for v in vs if "leaky" in v.name), key=lambda v: v.cv_f1)
    assert leaky.cv_f1 > pre.cv_f1 + 0.3          # the notebook's score is leakage
    assert pre.cv_f1 < 0.45                      # pre-publication signal is near chance
    proba = shorts.predict_proba(pre, category="Tech", duration_sec=30, hashtags_count=3, upload_hour=18)
    assert abs(sum(proba.values()) - 1) < 1e-6


def test_shorts_filters():
    df = shorts.load()
    f = shorts.apply_filters(df, ["Tech"], (20, 40), (0, 12))
    assert (f.category == "Tech").all() and f.duration_sec.between(20, 40).all()


# --------------------------------------------------------------------- ads
def test_ads_load_and_segment():
    df = ads.load()
    assert not df.duplicated().any() and df.attrs["raw_rows"] == 10000
    assert "Unknown" in set(df.gender)
    seg = ads.segment(df, 3)
    assert len(seg.labels) == len(df) and len(set(seg.labels)) == 3
    prof = ads.profile(df, seg.labels)
    assert prof["Users"].sum() == len(df)
    hold = ads.holdout_check(df, 3)
    assert 0 < hold["targeted_ctr"] < 1 and hold["n_test"] == pytest.approx(0.3 * len(df), abs=2)
    assert len(ads.insights(df, seg.labels, hold)) == 3


def test_ads_encoder_handles_unseen_and_missing_age():
    df = ads.load()
    enc = ads.Encoder().fit(df.head(500))
    x = enc.transform(df.tail(50).assign(device_type="Smart Fridge"))
    assert np.isfinite(x).all()


# --------------------------------------------------------------- countries
def test_countries_pipeline():
    df = countries.load()
    fit = countries.prepare(df)
    assert 2 <= fit.best_k <= 10 and fit.n_components >= 2
    lab = countries.cluster(fit, "K-Means", 4)
    assert len(set(lab)) == 4
    m = countries.metrics(fit.X_red, lab)
    assert -1 < m["Silhouette"] < 1
    assert countries.metrics(fit.X_red, np.zeros(len(df), dtype=int)) is None
    assert len(countries.insights(df, lab)) == 3
    share = countries.unscaled_variance_share(df)
    assert share.head(2).sum() > 0.9               # income + gdpp dominate unscaled variance
    assert "lowest" in countries.tier_names(df, lab)[int(df.assign(c=lab).groupby("c").gdpp.mean().idxmin())]


# --------------------------------------------------------------------- ipl
@pytest.fixture(scope="module")
def ipl_df():
    return ipl.clean(fake_ipl_raw())


def test_ipl_clean_normalises_names(ipl_df):
    assert "Delhi Daredevils" not in set(ipl_df.team1) and "Delhi Capitals" in set(ipl_df.team1)
    assert "M.Chinnaswamy Stadium" not in set(ipl_df.venue)
    assert "Feroz Shah Kotla" not in set(ipl_df.venue)
    assert ipl_df["date"].is_monotonic_increasing


def test_ipl_clean_rejects_bad_schema():
    with pytest.raises(ipl.DataUnavailable):
        ipl.clean(pd.DataFrame({"a": [1]}))


def test_ipl_tables(ipl_df):
    t = ipl.team_table(ipl_df)
    assert (t["Won"] <= t["Played"]).all() and t["Titles"].sum() == 17
    ts = ipl.toss_stats(ipl_df)
    assert 0 <= ts["toss_win_match_win"] <= 1
    assert ipl.venue_table(ipl_df, 1)["Matches"].sum() == len(ipl.decided(ipl_df))
    assert len(ipl.insights(ipl_df)) == 3


def test_ipl_form_has_no_lookahead(ipl_df):
    d = ipl.add_form(ipl_df)
    first = d.iloc[0]
    assert first.form1 == 0.5 and first.form2 == 0.5          # prior only, before any match
    changed = ipl_df.copy()
    changed.loc[len(changed) - 1, "winner"] = changed.loc[len(changed) - 1, "team1"]
    d2 = ipl.add_form(changed)
    assert (d.form1.iloc[:-1] == d2.form1.iloc[:-1]).all()    # last result cannot change earlier rows


def test_ipl_model_split_and_backtest(ipl_df):
    res = ipl.train_win_model(ipl_df)
    assert res.test_seasons == [2023, 2024] and res.n_train > res.n_test > 0
    assert 0 <= res.accuracy <= 1 and 0 <= res.auc <= 1
    bt = ipl.backtest(ipl_df, 3)
    assert list(bt.Season) == [2022, 2023, 2024]


def test_ipl_download_failure_is_clear(tmp_path):
    with pytest.raises(ipl.DataUnavailable, match="Could not download"):
        ipl.download("http://127.0.0.1:9/none.csv", tmp_path / "x.csv", timeout=2)
