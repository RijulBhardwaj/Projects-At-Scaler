"""IPL 2008-2024: match-level analytics and a leak-free pre-match win model.

The CSV is not stored in the repo; it is downloaded once (with a timeout) from the
public URL used by the notebook and cached under ``.cache/``.
"""
from __future__ import annotations

import urllib.request
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .paths import CACHE_DIR

IPL_URL = ("https://d2beiqkhq929f0.cloudfront.net/public_assets/assets/000/158/850/original/"
           "IPL_2008-2024.csv?1760202529")
CACHE_PATH = CACHE_DIR / "IPL_2008-2024.csv"

TEAM_ALIASES = {"Delhi Daredevils": "Delhi Capitals", "Kings XI Punjab": "Punjab Kings",
                "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
                "Rising Pune Supergiants": "Rising Pune Supergiant"}
VENUE_ALIASES = {"M.Chinnaswamy Stadium": "M Chinnaswamy Stadium",
                 "Feroz Shah Kotla": "Arun Jaitley Stadium",
                 "Punjab Cricket Association Stadium": "Punjab Cricket Association IS Bindra Stadium",
                 "Rajiv Gandhi International Stadium": "Rajiv Gandhi International Stadium",
                 "Sardar Patel Stadium": "Narendra Modi Stadium",
                 "Sardar Patel Stadium, Motera": "Narendra Modi Stadium"}
REQUIRED = {"season", "team1", "team2", "toss_winner", "toss_decision", "winner", "venue",
            "match_type", "player_of_match", "date", "id"}


class DataUnavailable(RuntimeError):
    pass


def download(url: str = IPL_URL, dest=None, timeout: int = 30):
    dest = dest or CACHE_PATH
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310  # nosec B310 - fixed https URL
            data = r.read()
    except Exception as e:  # network, DNS, HTTP
        raise DataUnavailable(f"Could not download the IPL dataset ({type(e).__name__}: {e}).") from e
    dest.write_bytes(data)
    return dest


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED - set(raw.columns)
    if missing:
        raise DataUnavailable(f"File is missing expected columns: {sorted(missing)}")
    df = raw.copy()
    for c in ("team1", "team2", "toss_winner", "winner"):
        df[c] = df[c].replace(TEAM_ALIASES)
    v = df["venue"].str.replace(r",.*$", "", regex=True).str.strip()
    df["venue"] = v.replace(VENUE_ALIASES)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "id"]).reset_index(drop=True)
    df["is_playoff"] = (df["match_type"] != "League").astype(int)
    bat_first = np.where(df["toss_decision"] == "bat", df["toss_winner"],
                         np.where(df["toss_winner"] == df["team1"], df["team2"], df["team1"]))
    df["bat_first"] = bat_first
    return df


def load(path=None) -> pd.DataFrame:
    """Load from path/cache, downloading once if needed."""
    p = path or CACHE_PATH
    if not p.exists():
        download(dest=p)
    return clean(pd.read_csv(p))


def decided(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["winner"].notna()]


def team_table(df: pd.DataFrame) -> pd.DataFrame:
    d = decided(df)
    teams = sorted(set(d["team1"]) | set(d["team2"]))
    rows = []
    for t in teams:
        played = d[(d.team1 == t) | (d.team2 == t)]
        if len(played):
            rows.append({"Team": t, "Played": len(played), "Won": int((played.winner == t).sum())})
    out = pd.DataFrame(rows)
    out["Win %"] = out["Won"] / out["Played"]
    titles = df[df.match_type == "Final"]["winner"].value_counts()
    out["Titles"] = out["Team"].map(titles).fillna(0).astype(int)
    return out.sort_values("Win %", ascending=False).reset_index(drop=True)


def toss_stats(df: pd.DataFrame) -> dict:
    d = decided(df)
    won = (d.toss_winner == d.winner)
    by_dec = d.assign(w=won).groupby("toss_decision")["w"].agg(["mean", "size"])
    bat_first_win = (d.bat_first == d.winner)
    return {"toss_win_match_win": float(won.mean()), "n": len(d),
            "by_decision": by_dec, "bat_first_win": float(bat_first_win.mean())}


def venue_table(df: pd.DataFrame, min_matches: int = 20) -> pd.DataFrame:
    d = decided(df).assign(bf=lambda x: x.bat_first == x.winner)
    g = d.groupby("venue").agg(Matches=("id", "size"), **{"Bat-first win %": ("bf", "mean")})
    return g[g.Matches >= min_matches].sort_values("Bat-first win %", ascending=False).reset_index()


def potm_leaders(df: pd.DataFrame, top: int = 15) -> pd.DataFrame:
    s = df["player_of_match"].dropna().value_counts().head(top)
    return s.rename_axis("Player").reset_index(name="Awards")


def insights(df: pd.DataFrame) -> list[str]:
    d = decided(df)
    if len(d) < 30:
        return ["Too few decided matches for stable statistics (need 30+)."]
    out = []
    t = team_table(df).query("Played >= 20")
    if len(t):
        r = t.iloc[0]
        out.append(f"**{r.Team}** has the best win rate among teams with 20+ matches: "
                   f"{r['Win %']:.1%} over {int(r.Played)} decided matches.")
    ts = toss_stats(df)
    lo = ts["toss_win_match_win"] - 1.96 * np.sqrt(0.25 / ts["n"])
    hi = ts["toss_win_match_win"] + 1.96 * np.sqrt(0.25 / ts["n"])
    out.append(f"Winning the toss wins the match {ts['toss_win_match_win']:.1%} of the time "
               f"(95% interval around 50%: {0.5 - (hi - lo) / 2:.1%}-{0.5 + (hi - lo) / 2:.1%}); "
               f"teams batting first win {ts['bat_first_win']:.1%}.")
    p = potm_leaders(df, 1)
    if len(p):
        out.append(f"**{p.Player.iloc[0]}** has the most Player of the Match awards "
                   f"({int(p.Awards.iloc[0])}).")
    return out


# ---------------------------------------------------------------- model
@dataclass
class ModelResult:
    accuracy: float
    auc: float
    baseline_acc: float
    n_train: int
    n_test: int
    test_seasons: list[int]
    pipeline: Pipeline
    coefs: pd.DataFrame


def add_form(df: pd.DataFrame) -> pd.DataFrame:
    """Win rate of each team in all strictly earlier matches (0.5 prior), no look-ahead."""
    wins, played = {}, {}
    f1, f2 = [], []
    for r in df.itertuples():
        for team, out in ((r.team1, f1), (r.team2, f2)):
            n = played.get(team, 0)
            out.append((wins.get(team, 0) + 5) / (n + 10))  # shrunk toward 0.5
        for team in (r.team1, r.team2):
            played[team] = played.get(team, 0) + 1
        if isinstance(r.winner, str):
            wins[r.winner] = wins.get(r.winner, 0) + 1
    out = df.copy()
    out["form1"], out["form2"] = f1, f2
    out["form_diff"] = out["form1"] - out["form2"]
    out["toss_is_team1"] = (out["toss_winner"] == out["team1"]).astype(int)
    out["team1_wins"] = (out["winner"] == out["team1"]).astype(int)
    return out


def train_win_model(df: pd.DataFrame, test_from: int | None = None,
                    test_to: int | None = None) -> ModelResult:
    """Predict 'team1 wins' from pre-match info. Train on seasons < test_from, test on the rest."""
    d = add_form(df)
    d = d[d["winner"].notna()]
    last = int(d["season"].max())
    test_from = test_from or last - 1  # last two seasons held out
    top_v = d.loc[d.season < test_from, "venue"].value_counts().head(12).index
    d["venue_g"] = np.where(d["venue"].isin(top_v), d["venue"], "Other")
    num, cat = ["form_diff", "toss_is_team1", "is_playoff"], ["toss_decision", "venue_g"]
    te_to = test_to if test_to is not None else last
    tr, te = d[d.season < test_from], d[(d.season >= test_from) & (d.season <= te_to)]
    pre = ColumnTransformer([("n", StandardScaler(), num),
                             ("c", OneHotEncoder(handle_unknown="ignore"), cat)])
    pipe = Pipeline([("pre", pre), ("m", LogisticRegression(C=0.5, max_iter=1000))])
    pipe.fit(tr[num + cat], tr["team1_wins"])
    p = pipe.predict_proba(te[num + cat])[:, 1]
    names = pipe.named_steps["pre"].get_feature_names_out()
    coefs = (pd.DataFrame({"Feature": names, "Coefficient": pipe.named_steps["m"].coef_[0]})
             .assign(abs_=lambda x: x.Coefficient.abs()).sort_values("abs_", ascending=False)
             .drop(columns="abs_"))
    base_acc = float(((te["team1_wins"] == int(tr["team1_wins"].mean() >= 0.5))).mean())
    return ModelResult(float(accuracy_score(te["team1_wins"], p >= 0.5)),
                       float(roc_auc_score(te["team1_wins"], p)), base_acc,
                       len(tr), len(te), sorted(te["season"].unique().tolist()), pipe, coefs)


def backtest(df: pd.DataFrame, n_seasons: int = 5) -> pd.DataFrame:
    """Rolling origin: for each of the last seasons, train on all earlier seasons, test on it."""
    last = int(df["season"].max())
    rows = []
    for s in range(last - n_seasons + 1, last + 1):
        m = train_win_model(df, test_from=s, test_to=s)
        rows.append({"Season": s, "Matches": m.n_test, "Model accuracy": m.accuracy,
                     "Baseline accuracy": m.baseline_acc, "AUC": m.auc})
    return pd.DataFrame(rows)
