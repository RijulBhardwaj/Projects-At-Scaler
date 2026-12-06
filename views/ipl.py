import plotly.express as px
import streamlit as st

from lab import ipl as model
from lab import winprob
from lab.ui import insights_box, metric_cards, notebook_buttons, page_header


@st.cache_data(show_spinner="Loading IPL data (downloaded once, then cached)...")
def _load():
    return model.load()


@st.cache_data(show_spinner="Fitting win model and backtest...")
def _model(df):
    return model.train_win_model(df), model.backtest(df)


@st.cache_data(show_spinner="Downloading Cricsheet ball-by-ball data (7 MB, once) and building states...")
def _states():
    return winprob.build_states(winprob.load_raw())


@st.cache_data(show_spinner="Fitting win-probability models...")
def _wp(states):
    return winprob.fit(states)


def _inplay():
    st.markdown(
        "**In-play win probability for the chasing team**, from ball-by-ball data "
        "([Cricsheet](https://cricsheet.org), ODC-By licence, downloaded at runtime). Every second-innings delivery is a "
        "row: runs needed, balls left, wickets lost and run rates. Trained on earlier seasons, scored on the three most "
        "recent seasons it has never seen.")
    try:
        states = _states()
    except winprob.DataUnavailable as e:
        st.error(f"{e} Check your network and reload.")
        return
    res = _wp(states)
    best = res.table.iloc[2]
    base = res.table.iloc[0]
    metric_cards([("Held-out accuracy (all balls)", f"{best['Accuracy']:.1%}"),
                  ("Always-chase-rate baseline", f"{base['Accuracy']:.1%}"),
                  ("ROC AUC", f"{best['ROC AUC']:.3f}"), ("Log loss (baseline 0.69)", f"{best['Log loss']:.3f}")])
    st.caption(f"Train: {res.n_train_matches} chases before {res.test_seasons[0]}. Test: {res.n_test_matches} chases, "
               f"{res.n_test_rows:,} deliveries, seasons {res.test_seasons[0]}-{res.test_seasons[1]}. Shortened, tied and "
               "abandoned matches are excluded; DLS-revised targets are not in the data. This replaces the pre-match "
               "model above, which could not beat the baseline (46.5% vs 52.1% on its own test set).")
    st.dataframe(res.table.style.format({"Log loss": "{:.3f}", "Brier": "{:.3f}", "ROC AUC": "{:.3f}",
                                         "Accuracy": "{:.1%}"}), hide_index=True, width="stretch")
    st.info("Scoreboard state carries nearly all the signal: adding last-12-balls momentum and team Elo did not improve "
            "held-out log loss, and the boosted model only edges the plain logistic regression.")
    st.dataframe(res.by_phase.style.format({c: "{:.3f}" for c in res.by_phase.columns if c != "Phase"}
                                           | {"Full model accuracy": "{:.1%}", "Scoreboard accuracy": "{:.1%}"}),
                 hide_index=True, width="stretch")
    cal = res.calibration
    fig = px.line(cal, x="Predicted", y="Observed", markers=True, title="Reliability on held-out seasons")
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line_dash="dash")
    st.plotly_chart(fig, width="stretch")
    st.caption("Honest caveat: mid-range probabilities are under-confident on 2024-2026 (chasers won more often than "
               "predicted), consistent with higher-scoring recent seasons that the older training data does not show.")
    st.subheader("What-if")
    c = st.columns(4)
    tgt = c[0].number_input("Target", 80, 300, 180)
    score = c[1].number_input("Score", 0, 299, 90)
    ov = c[2].number_input("Overs (e.g. 10.2)", 0.0, 19.5, 10.0, 0.1, format="%.1f")
    wk = c[3].number_input("Wickets lost", 0, 9, 2)
    if ov % 1 > 0.55:
        st.warning("Overs use .1 to .5 for balls.")
    else:
        w = winprob.what_if(res, int(tgt), int(score), float(ov), int(wk))
        st.metric("Chasing team win probability", f"{w['full']:.0%}", help=f"Scoreboard logistic: {w['scoreboard']:.0%}")
    st.subheader("Replay a held-out match")
    mids = sorted(res.test_pred.match_id.unique())
    mid = st.selectbox("Match id", mids, index=len(mids) - 1)
    m = res.test_pred[res.test_pred.match_id == mid]
    m = m.assign(Over=m.balls_bowled / 6)
    fig2 = px.line(m, x="Over", y=["p_full", "p_scoreboard"], title=f"Chasing team win probability, match {mid} "
                   f"({'chase succeeded' if m.chase_win.iloc[0] else 'chase failed'})")
    fig2.update_yaxes(range=[0, 1])
    st.plotly_chart(fig2, width="stretch")


def _get_data():
    try:
        return _load()
    except model.DataUnavailable as e:
        st.error(f"{e} The dataset is not stored in this repo. Check your network and reload, or upload "
                 "the CSV (`IPL_2008-2024.csv`) below.")
        up = st.file_uploader("IPL_2008-2024.csv", type="csv")
        if up is None:
            return None
        import pandas as pd
        try:
            return model.clean(pd.read_csv(up))
        except model.DataUnavailable as e2:
            st.error(str(e2))
            return None


def render():
    page_header("ipl", "Data source: public CSV used by the notebook, downloaded at runtime (not in the repo).")
    notebook_buttons("ipl")
    top = st.radio("View", ["Match analytics", "In-play win probability (ball-by-ball)"], horizontal=True)
    if top.startswith("In-play"):
        _inplay()
        return
    df = _get_data()
    if df is None:
        return
    with st.sidebar:
        st.header("Filters")
        s0, s1 = int(df.season.min()), int(df.season.max())
        seasons = st.slider("Seasons", s0, s1, (s0, s1))
        stage = st.radio("Matches", ["All", "League only", "Playoffs only"])
        teams = sorted(set(df.team1) | set(df.team2))
        team = st.selectbox("Focus team", ["All teams"] + teams)
    f = df[df.season.between(*seasons)]
    if stage != "All":
        f = f[f.is_playoff == (stage == "Playoffs only")]
    if team != "All teams":
        f = f[(f.team1 == team) | (f.team2 == team)]
    if len(f) < 10:
        st.warning("Too few matches for these filters.")
        return
    metric_cards([("Matches", f"{len(f):,}"), ("Seasons", f"{f.season.nunique()}"),
                  ("Venues", f"{f.venue.nunique()}"), ("Teams", f"{len(set(f.team1) | set(f.team2))}")])
    insights_box(model.insights(f))

    t1, t2, t3, t4 = st.tabs(["Teams", "Toss & venues", "Players", "Model (held-out)"])
    with t1:
        tt = model.team_table(f)
        st.plotly_chart(px.bar(tt, x="Win %", y="Team", orientation="h", hover_data=["Played", "Titles"],
                               title="Win rate by team (decided matches)")
                        .update_yaxes(categoryorder="total ascending"), width="stretch")
        st.dataframe(tt.style.format({"Win %": "{:.1%}"}), hide_index=True, width="stretch")
        per = (model.decided(f).groupby("season").size().reset_index(name="Decided matches"))
        st.plotly_chart(px.bar(per, x="season", y="Decided matches", title="Decided matches per season"),
                        width="stretch")
    with t2:
        ts = model.toss_stats(f)
        bd = ts["by_decision"].reset_index().rename(columns={"mean": "Toss winner wins match", "size": "Matches"})
        st.dataframe(bd.style.format({"Toss winner wins match": "{:.1%}"}), hide_index=True, width="stretch")
        minm = st.slider("Minimum matches per venue", 10, 60, 20)
        vt = model.venue_table(f, minm)
        if vt.empty:
            st.info("No venue has that many matches under the current filters.")
        else:
            st.plotly_chart(px.bar(vt, x="Bat-first win %", y="venue", orientation="h", hover_data=["Matches"],
                                   title="Win rate of the team batting first, by venue")
                            .add_vline(x=0.5, line_dash="dash").update_yaxes(categoryorder="total ascending"),
                            width="stretch")
            st.caption("Above the dashed 50% line, defending a total has worked better at that venue; below it, "
                       "chasing has. Small venues swing a lot; check the match counts.")
    with t3:
        top = st.slider("Players to show", 5, 30, 15)
        pl = model.potm_leaders(f, top)
        st.plotly_chart(px.bar(pl, x="Awards", y="Player", orientation="h", title="Player of the Match awards")
                        .update_yaxes(categoryorder="total ascending"), width="stretch")
        st.caption("This file is match-level: it has no ball-by-ball batting or bowling data, so player "
                   "analytics here are limited to Player of the Match.")
    with t4:
        res, bt = _model(df)
        st.markdown(
            f"Predicts whether **team1** wins from information known before the first ball: each team's "
            f"win rate in all earlier matches (no look-ahead), who won the toss, toss decision, venue and "
            f"stage. **Train:** seasons before {res.test_seasons[0]} ({res.n_train} matches). "
            f"**Held-out test:** seasons {res.test_seasons[0]}-{res.test_seasons[-1]} ({res.n_test} matches). "
            "Trained on all seasons, independent of the sidebar filters.")
        metric_cards([("Test accuracy", f"{res.accuracy:.1%}"), ("Always-majority baseline", f"{res.baseline_acc:.1%}"),
                      ("Test ROC AUC", f"{res.auc:.2f}")],
                     {"Test ROC AUC": "0.50 = no better than a coin flip"})
        st.markdown("**Rolling backtest (train on all earlier seasons, test on the next one)**")
        st.dataframe(bt.style.format({"Model accuracy": "{:.1%}", "Baseline accuracy": "{:.1%}", "AUC": "{:.2f}"}),
                     hide_index=True, width="stretch")
        w = (bt["Matches"] * bt["Model accuracy"]).sum() / bt["Matches"].sum()
        b = (bt["Matches"] * bt["Baseline accuracy"]).sum() / bt["Matches"].sum()
        st.info(f"Pooled over {int(bt['Matches'].sum())} backtest matches the model scores {w:.1%} against "
                f"{b:.1%} for the baseline. "
                + ("Pre-match information does not beat the baseline, which matches how close T20 matches are."
                   if w <= b + 0.02 else "The model beats the baseline by a small margin."))
        st.dataframe(res.coefs.head(10), hide_index=True, width="stretch")
