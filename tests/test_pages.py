"""Smoke test per page with streamlit.testing.v1.AppTest (no network, no LLM)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from lab import ipl
from lab.catalog import CASES

from .helpers import fake_ipl_raw

T = 240
ROOT = Path(__file__).resolve().parent.parent


def _run(fn, *args):
    at = AppTest.from_function(fn, args=args, default_timeout=T)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _co2():
    from views import co2
    co2.render()


def _shorts():
    from views import shorts
    shorts.render()


def _ads():
    from views import ads
    ads.render()


def _countries():
    from views import countries
    countries.render()


def _ipl():
    from views import ipl
    ipl.render()


def _home():
    from views import home
    home.render()


def _summary(slug):
    from views import summary
    summary.render(slug)


@pytest.fixture(autouse=True)
def _clear():
    import streamlit as st
    st.cache_data.clear()
    yield


def test_main_app_boots():
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=T).run()
    assert not at.exception
    assert at.title[0].value == "Case study lab"


def test_home():
    at = _run(_home)
    assert len(at.dataframe) == 1


def test_co2_page_filter_and_model():
    at = _run(_co2)
    assert at.title[0].value == "CO2 Emission Case Study"
    n0 = at.metric[0].value
    at.sidebar.multiselect[0].select("TOYOTA").run()
    assert not at.exception and at.metric[0].value != n0
    assert len(at.markdown) > 3          # live insights rendered


def test_shorts_page_filter():
    at = _run(_shorts)
    at.sidebar.multiselect[0].select("Tech").run()
    assert not at.exception
    from lab import shorts
    assert at.metric[0].value == str(int((shorts.load().category == "Tech").sum()))


def test_ads_page_filter():
    at = _run(_ads)
    at.sidebar.multiselect[0].select("Mobile").run()
    assert not at.exception


def test_countries_page_switch_method():
    at = _run(_countries)
    at.sidebar.selectbox[0].select("Hierarchical (Ward)").run()
    assert not at.exception
    at.sidebar.selectbox[0].select("DBSCAN").run()
    assert not at.exception


def test_ipl_page_with_cached_file(tmp_path, monkeypatch):
    p = tmp_path / "ipl.csv"
    fake_ipl_raw().to_csv(p, index=False)
    monkeypatch.setattr(ipl, "CACHE_PATH", p)
    at = _run(_ipl)
    at.sidebar.selectbox[0].select("Chennai Super Kings").run()
    assert not at.exception


def test_ipl_page_download_failure_degrades(tmp_path, monkeypatch):
    monkeypatch.setattr(ipl, "CACHE_PATH", tmp_path / "missing.csv")

    def boom(*a, **k):
        raise ipl.DataUnavailable("Could not download the IPL dataset (test).")
    monkeypatch.setattr(ipl, "download", boom)
    at = _run(_ipl)
    assert any("Could not download" in e.value for e in at.error)


@pytest.mark.parametrize("slug", [c.slug for c in CASES if not c.interactive])
def test_summary_pages(slug):
    at = _run(_summary, slug)
    assert any("Summary page" in i.value for i in at.info)
