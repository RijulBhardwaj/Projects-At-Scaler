"""Filesystem locations and GitHub links for the case-study folders."""
from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent
PROJECTS = ROOT / "Projects at Scaler"
CACHE_DIR = ROOT / ".cache"
REPO_BLOB = "https://github.com/RijulBhardwaj/projects-at-scaler/blob/main/"

CO2_CSV = PROJECTS / "CO2 Emission Case Study" / "CO2_Emissions.csv"
SHORTS_CSV = (PROJECTS / "Case Study YouTube Shorts Performance Prediction"
              / "youtube_shorts_performance_dataset.csv")
ADS_CSV = PROJECTS / "Case Study Ad Targeting Optimization" / "ad_click_dataset.csv"
COUNTRY_CSV = (PROJECTS / "Uncovering Hidden Country Segments for Global Development Strategy"
               / "Country-data.csv")
AD_CLICK_TEST_CSV = PROJECTS / "Ad Click Prediction" / "Ad_Click_prediciton_test.csv"
PLATE_RUNS = (PROJECTS / "Street View Privacy Protection System (License Plate Detection & Blurring)"
              / "runs" / "detect")


def github_link(path: Path | str) -> str:
    """Link to a repo file on GitHub (path absolute or relative to the repo root)."""
    p = Path(path)
    rel = p.relative_to(ROOT) if p.is_absolute() else p
    return REPO_BLOB + quote(rel.as_posix())
