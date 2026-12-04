import pandas as pd
import plotly.express as px
import streamlit as st

from lab import shorts as sh
from lab.ui import insights_box, metric_cards, notebook_buttons, page_header


@st.cache_data
def _load():
    return sh.load()


@st.cache_resource(show_spinner="Training models (cached)...")
def _train():
    return sh.train_all(_load())


def render():
    df = _load()
    page_header("shorts")
    notebook_buttons("shorts")
    with st.sidebar:
        st.header("Filters")
        cats = st.multiselect("Category", sorted(df["category"].unique()))
        dur = st.slider("Duration (s)", int(df.duration_sec.min()), int(df.duration_sec.max()),
                        (int(df.duration_sec.min()), int(df.duration_sec.max())))
        hrs = st.slider("Upload hour", 0, 23, (0, 23))
    f = sh.apply_filters(df, cats, dur, hrs)
    if f.empty:
        st.warning("No Shorts match these filters.")
        return
    metric_cards([("Shorts", f"{len(f):,}"), ("Median engagement", f"{f.engagement_rate.median():.1%}"),
                  ("Median views", f"{f.views.median():,.0f}"),
                  ("High-performance share", f"{(f.performance == 'High').mean():.0%}")],
                 {"Median engagement": "Engagement rate = (likes + comments + shares) / views"})
    insights_box(sh.insights(f))

    t_explore, t_model, t_pred = st.tabs(["Explore", "Model (held-out)", "Predict before publishing"])
    with t_explore:
        a, b = st.columns(2)
        order = ["Low", "Medium", "High"]
        a.plotly_chart(px.histogram(f, x="performance", category_orders={"performance": order},
                                    title="Performance tier (tertiles of engagement rate)"), width="stretch")
        b.plotly_chart(px.box(f, x="category", y="engagement_rate", title="Engagement rate by category"),
                       width="stretch")
        hour = f.groupby("upload_hour")["engagement_rate"].median().reset_index()
        a, b = st.columns(2)
        a.plotly_chart(px.line(hour, x="upload_hour", y="engagement_rate", markers=True,
                               title="Median engagement by upload hour"), width="stretch")
        b.plotly_chart(px.scatter(f, render_mode="svg", x="duration_sec", y="engagement_rate", color="performance",
                                  category_orders={"performance": order}, opacity=0.7,
                                  title="Duration vs engagement"), width="stretch")
        st.caption("Titles in this dataset are placeholders (\"Short Video #N\"), so title features carry "
                   "no information and are not used.")

    with t_model:
        variants = _train()
        st.markdown(
            "**The notebook reports about 95% accuracy, but that score is inflated.** Its features include "
            "likes, comments, shares and views, and the target is *defined* as (likes + comments + shares) / "
            "views. Below, the same models are trained with and without those columns.")
        rows = [{"Feature set · model": v.name, "CV macro-F1 (train)": v.cv_f1,
                 "Test accuracy": v.test_acc, "± 1 s.e.": v.acc_se, "Test macro-F1": v.test_f1,
                 "Test ROC AUC (OvR)": v.test_auc, "Majority baseline": v.baseline_acc} for v in variants]
        st.dataframe(pd.DataFrame(rows).style.format(
            {c: "{:.3f}" for c in ["CV macro-F1 (train)", "Test accuracy", "± 1 s.e.", "Test macro-F1",
                                   "Test ROC AUC (OvR)", "Majority baseline"]}),
            hide_index=True, width="stretch")
        n = variants[0].n_test
        st.caption(f"Stratified 80/20 split (fixed seed): test set = {n} Shorts, so one standard error on "
                   "accuracy is about ±6 points. CV is 5-fold on the 240 training Shorts. A random guess "
                   "scores about 33% on three balanced tiers.")
        pre = sh.best_pre_publication(variants)
        gap = pre.cv_f1 - 1 / 3
        st.info(f"Pre-publication features (duration, hashtags, hour, category) reach CV macro-F1 "
                f"{pre.cv_f1:.2f} against a chance level of 0.33: "
                + ("no usable signal." if gap < 0.05 else "some signal."))

    with t_pred:
        pre = sh.best_pre_publication(_train())
        st.caption(f"Model: {pre.name}, trained on pre-publication fields only.")
        c = st.columns(4)
        cat = c[0].selectbox("Category", sorted(df["category"].unique()))
        dur_v = c[1].slider("Duration (s)", int(df.duration_sec.min()), int(df.duration_sec.max()), 30)
        tags = c[2].slider("Hashtags", 0, int(df.hashtags_count.max()), 3)
        hour_v = c[3].slider("Upload hour", 0, 23, 18)
        proba = sh.predict_proba(pre, category=cat, duration_sec=dur_v, hashtags_count=tags,
                                 upload_hour=hour_v)
        st.plotly_chart(px.bar(x=list(proba), y=list(proba.values()), labels={"x": "Tier", "y": "Probability"},
                               title="Predicted engagement tier"), width="stretch")
        st.warning("Treat this as a demonstration. Held-out and cross-validated scores are close to chance, "
                   "so these probabilities should not drive publishing decisions.")
