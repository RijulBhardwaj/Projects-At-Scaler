"""In-play IPL win probability for the chasing team, from Cricsheet ball-by-ball data.

Source: https://cricsheet.org/downloads/ipl_csv2.zip (Open Data Commons Attribution License),
downloaded once at runtime and cached under ``.cache/``; not stored in the repo.

One row per second-innings delivery. The label is whether the chasing team won, derived from the
scores (matches that were shortened or abandoned and ties are dropped, see ``build_states``).
Models are evaluated on whole held-out seasons; rows of one match never straddle train and test.
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .ipl import TEAM_ALIASES
from .paths import CACHE_DIR

ZIP_URL = "https://cricsheet.org/downloads/ipl_csv2.zip"
CACHE_PATH = CACHE_DIR / "cricsheet_ipl_all_matches.csv"

BASE_FEATURES = ["runs_needed", "balls_left", "wickets_lost", "crr", "rrr", "rrr_minus_crr"]
EXTRA_FEATURES = BASE_FEATURES + ["runs_last12", "elo_diff"]  # momentum and team strength (tested, do not help)
NOT_OUT = {"retired hurt"}


class DataUnavailable(RuntimeError):
    pass


def download(url: str = ZIP_URL, dest=CACHE_PATH, timeout: int = 60):
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310  # nosec B310 - fixed https URL
            raw = r.read()
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            dest.write_bytes(z.read("all_matches.csv"))
    except Exception as e:
        raise DataUnavailable(f"Could not download Cricsheet ball-by-ball data ({type(e).__name__}: {e}).") from e
    return dest


def load_raw(path=None) -> pd.DataFrame:
    p = path or CACHE_PATH
    if not p.exists():
        download(dest=p)
    cols = ["match_id", "start_date", "venue", "innings", "batting_team", "bowling_team", "runs_off_bat",
            "extras", "wides", "noballs", "wicket_type", "player_dismissed"]
    return pd.read_csv(p, usecols=cols, low_memory=False)


def _prep(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw[raw.innings.isin([1, 2])].copy()  # innings 3+ are super overs
    d["batting_team"] = d.batting_team.replace(TEAM_ALIASES)
    d["bowling_team"] = d.bowling_team.replace(TEAM_ALIASES)
    d["venue"] = d.venue.str.replace(r",.*$", "", regex=True).str.strip()
    d["date"] = pd.to_datetime(d.start_date)
    d["season"] = d.date.dt.year
    d["runs"] = d.runs_off_bat + d.extras
    d["legal"] = (d.wides.isna() & d.noballs.isna()).astype(int)
    d["wkt"] = (d.player_dismissed.notna() & ~d.wicket_type.isin(NOT_OUT)).astype(int)
    d = d.sort_values(["date", "match_id", "innings"], kind="stable").reset_index(drop=True)
    g = d.groupby(["match_id", "innings"])
    d["score"] = g.runs.cumsum()
    d["balls_bowled"] = g.legal.cumsum()
    d["wickets_lost"] = g.wkt.cumsum()
    return d


def _match_table(d: pd.DataFrame) -> pd.DataFrame:
    """One row per match: first-innings total, outcome flags, pre-match venue par and Elo difference."""
    inn = d.groupby(["match_id", "innings"]).agg(
        total=("score", "max"), balls=("balls_bowled", "max"), wkts=("wickets_lost", "max"),
        date=("date", "first"), season=("season", "first"), venue=("venue", "first"),
        bat=("batting_team", "first"), bowl=("bowling_team", "first")).unstack("innings")
    m = pd.DataFrame({
        "date": inn[("date", 1)], "season": inn[("season", 1)], "venue": inn[("venue", 1)],
        "team1": inn[("bat", 1)], "team2": inn[("bowl", 1)],
        "total1": inn[("total", 1)], "balls1": inn[("balls", 1)], "wkts1": inn[("wkts", 1)],
        "total2": inn[("total", 2)], "balls2": inn[("balls", 2)], "wkts2": inn[("wkts", 2)]}).dropna()
    full1 = (m.balls1 >= 120) | (m.wkts1 >= 10)
    chased = m.total2 > m.total1
    over2 = (m.balls2 >= 120) | (m.wkts2 >= 10)
    m = m[full1 & (chased | over2) & (m.total2 != m.total1)].copy()  # drops ties, rain, abandoned
    m["chase_win"] = (m.total2 > m.total1).astype(int)
    m = m.sort_values(["date"], kind="stable")
    # venue par: mean first-innings total at the venue over strictly earlier matches (prior 160)
    par, seen = [], {}
    for v, t in zip(m.venue, m.total1):
        s, n = seen.get(v, (0.0, 0))
        par.append((s + 160 * 5) / (n + 5))  # shrink toward 160 with weight of 5 matches
        seen[v] = (s + t, n + 1)
    m["venue_par"] = par
    # Elo from earlier matches only (team1 bats first, team2 chases)
    elo, d_elo = {}, []
    for t1, t2, cw in zip(m.team1, m.team2, m.chase_win):
        r1, r2 = elo.get(t1, 1500.0), elo.get(t2, 1500.0)
        d_elo.append(r2 - r1)  # positive = chasing team rated higher
        e2 = 1 / (1 + 10 ** ((r1 - r2) / 400))
        elo[t1], elo[t2] = r1 + 20 * ((1 - cw) - (1 - e2)), r2 + 20 * (cw - e2)
    m["elo_diff"] = d_elo
    return m


def build_states(raw: pd.DataFrame) -> pd.DataFrame:
    """Second-innings delivery states with features and the chase_win label."""
    d = _prep(raw)
    m = _match_table(d)
    s = d[(d.innings == 2) & d.match_id.isin(m.index)].copy()
    s = s.join(m[["total1", "chase_win", "venue_par", "elo_diff"]], on="match_id")
    s["target"] = s.total1 + 1
    s["runs_needed"] = s.target - s.score
    s["balls_left"] = (120 - s.balls_bowled).clip(lower=0)
    s["crr"] = np.where(s.balls_bowled > 0, s.score * 6 / s.balls_bowled.clip(lower=1), 0.0)
    s["rrr"] = np.where(s.balls_left > 0, s.runs_needed.clip(lower=0) * 6 / s.balls_left.clip(lower=1), 36.0)
    s["rrr_minus_crr"] = s.rrr - s.crr
    s["runs_last12"] = s.groupby("match_id").runs.transform(lambda x: x.rolling(12, min_periods=1).sum())
    s = s[(s.runs_needed > 0) & (s.balls_left > 0) & (s.wickets_lost < 10)]  # undecided states only
    return s.rename(columns={"venue": "venue_name"}).reset_index(drop=True)


def _metrics(y, p) -> dict:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return {"log_loss": float(log_loss(y, p)), "brier": float(brier_score_loss(y, p)),
            "auc": float(roc_auc_score(y, p)), "accuracy": float(accuracy_score(y, p >= 0.5))}


@dataclass
class Result:
    test_seasons: tuple[int, int]
    n_train_matches: int
    n_test_matches: int
    n_test_rows: int
    table: pd.DataFrame          # model comparison on all test rows
    by_phase: pd.DataFrame       # accuracy / log loss by overs completed
    calibration: pd.DataFrame    # reliability bins of the full model
    gbm: HistGradientBoostingClassifier
    scoreboard: object
    base_rate: float
    test_pred: pd.DataFrame      # match_id, balls_bowled, p_full, p_scoreboard, chase_win


def fit(states: pd.DataFrame, test_from: int | None = None, seed: int = 0) -> Result:
    last = int(states.season.max())
    test_from = test_from or last - 2  # the three most recent seasons in the data
    tr, te = states[states.season < test_from], states[states.season >= test_from]
    if te.match_id.nunique() < 10 or tr.match_id.nunique() < 50:
        raise ValueError("Not enough matches for a train/test split.")
    base = float(tr.groupby("match_id").chase_win.first().mean())
    sb = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    sb.fit(tr[BASE_FEATURES], tr.chase_win)

    def make_gbm():
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=300,
                                              l2_regularization=5.0, random_state=seed)
    gbm = make_gbm().fit(tr[BASE_FEATURES], tr.chase_win)
    gbm_x = make_gbm().fit(tr[EXTRA_FEATURES], tr.chase_win)
    y = te.chase_win.to_numpy()
    p_full = gbm.predict_proba(te[BASE_FEATURES])[:, 1]
    p_sb = sb.predict_proba(te[BASE_FEATURES])[:, 1]
    p_x = gbm_x.predict_proba(te[EXTRA_FEATURES])[:, 1]
    p_base = np.full(len(te), base)
    rows = [("Always the training chase-win rate", _metrics(y, p_base) | {"auc": 0.5}),
            ("Scoreboard logistic regression", _metrics(y, p_sb)),
            ("Gradient boosting on scoreboard state (used by the page)", _metrics(y, p_full)),
            ("Gradient boosting + last-12-balls momentum + team Elo", _metrics(y, p_x))]
    table = pd.DataFrame([{"Model": n, "Log loss": m["log_loss"], "Brier": m["brier"], "ROC AUC": m["auc"],
                           "Accuracy": m["accuracy"]} for n, m in rows])
    pred = te[["match_id", "balls_bowled", "chase_win"]].assign(p_full=p_full, p_scoreboard=p_sb)
    pred["overs_done"] = pred.balls_bowled // 6
    phases = []
    for lo, hi, name in [(0, 5, "Overs 1-5"), (6, 9, "Overs 6-10"), (10, 14, "Overs 11-15"), (15, 19, "Overs 16-20")]:
        g = pred[pred.overs_done.between(lo, hi)]
        if len(g) > 50 and g.chase_win.nunique() > 1:
            a, b = _metrics(g.chase_win, g.p_full), _metrics(g.chase_win, g.p_scoreboard)
            phases.append({"Phase": name, "Full model accuracy": a["accuracy"], "Scoreboard accuracy": b["accuracy"],
                           "Full model log loss": a["log_loss"], "Scoreboard log loss": b["log_loss"],
                           "Always-base-rate log loss": float(log_loss(g.chase_win, np.full(len(g), base)))})
    bins = pd.cut(pred.p_full, np.linspace(0, 1, 11), include_lowest=True)
    cal = (pred.groupby(bins, observed=True).agg(Predicted=("p_full", "mean"), Observed=("chase_win", "mean"),
                                                  Rows=("chase_win", "size")).reset_index(drop=True))
    return Result((test_from, last), tr.match_id.nunique(), te.match_id.nunique(), len(te), table,
                  pd.DataFrame(phases), cal, gbm, sb, base, pred)


def what_if(res: Result, target: int, score: int, overs_done: float, wickets_lost: int) -> dict:
    """Win probability for the chasing team in a hypothetical state (whole overs.balls, e.g. 12.3)."""
    whole, balls = int(overs_done), round((overs_done - int(overs_done)) * 10)
    bowled = whole * 6 + balls
    left = 120 - bowled
    need = target - score
    if need <= 0:
        return {"full": 1.0, "scoreboard": 1.0}
    if left <= 0 or wickets_lost >= 10:
        return {"full": 0.0, "scoreboard": 0.0}
    crr = score * 6 / bowled if bowled else 0.0
    rrr = need * 6 / left
    row = {"runs_needed": need, "balls_left": left, "wickets_lost": wickets_lost, "crr": crr, "rrr": rrr,
           "rrr_minus_crr": rrr - crr}
    x = pd.DataFrame([row])
    return {"full": float(res.gbm.predict_proba(x[BASE_FEATURES])[0, 1]),
            "scoreboard": float(res.scoreboard.predict_proba(x[BASE_FEATURES])[0, 1])}
