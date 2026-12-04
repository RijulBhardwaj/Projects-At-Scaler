import pandas as pd
import plotly.express as px
import streamlit as st

from lab import ads as ad
from lab.ui import insights_box, metric_cards, notebook_buttons, page_header


@st.cache_data
def _load():
    return ad.load()


@st.cache_data(show_spinner="Scoring candidate segment counts...")
def _sil():
    return ad.silhouette_by_k(_load())


@st.cache_data(show_spinner="Segmenting users...")
def _seg(k: int):
    df = _load()
    return ad.segment(df, k), ad.holdout_check(df, k)


def render():
    df = _load()
    page_header("ads")
    notebook_buttons("ads")
    sil = _sil()
    with st.sidebar:
        st.header("Segmentation")
        k = st.slider("Number of segments (K)", 2, 8, int(sil[sil.k >= 3].set_index("k").Silhouette.idxmax()),
                      help="Default = highest silhouette among K >= 3 (targeting needs several segments).")
        st.header("Filters")
        dev = st.multiselect("Device", sorted(df.device_type.unique()))
        pos = st.multiselect("Ad position", sorted(df.ad_position.unique()))
        tod = st.multiselect("Time of day", sorted(df.time_of_day.unique()))
        gen = st.multiselect("Gender", sorted(df.gender.unique()))
        a0, a1 = int(df.age.min()), int(df.age.max())
        age = st.slider("Age (users with age on file)", a0, a1, (a0, a1))
    seg, hold = _seg(k)
    d = df.assign(segment=seg.labels, x=seg.coords[:, 0], y=seg.coords[:, 1])
    m = d.age.between(*age) | d.age.isna()
    for col, sel in (("device_type", dev), ("ad_position", pos), ("time_of_day", tod), ("gender", gen)):
        if sel:
            m &= d[col].isin(sel)
    f = d[m]
    if f.empty:
        st.warning("No users match these filters.")
        return
    metric_cards([("Users", f"{len(f):,}"), ("CTR", f"{f.click.mean():.1%}"),
                  ("Segments", str(k)), ("Silhouette (in-sample)", f"{seg.silhouette:.2f}")],
                 {"Silhouette (in-sample)": "Cluster separation, -1 to 1; below 0.25 means weak structure."})
    raw_n = df.attrs.get('raw_rows', len(df))
    st.caption(f"{len(df):,} users after removing {raw_n - len(df):,} exact duplicate rows "
               "(duplicates carry more clicks, so keeping them would inflate CTR). Missing values stay visible as "
               "'Unknown'. Segments are fit on all users; filters only change what is shown.")
    insights_box(ad.insights(f, f.segment.values, hold))
    t1, t2, t3 = st.tabs(["Segments", "CTR drivers", "Held-out check"])
    with t1:
        d_plot = f.assign(segment=f.segment.astype(str))
        st.plotly_chart(px.scatter(d_plot, render_mode="svg", x="x", y="y", color="segment", opacity=0.5,
                                   labels={"x": "PC1", "y": "PC2"}, title="Users in 2-D PCA space"),
                        width="stretch")
        prof = ad.profile(f, f.segment.values)
        st.dataframe(prof.style.format({"CTR": "{:.1%}", "Median age": "{:.0f}"}), hide_index=True,
                     width="stretch")
        a, b = st.columns(2)
        a.plotly_chart(px.line(sil, x="k", y="Silhouette", markers=True, title="Silhouette by K"),
                       width="stretch")
        b.plotly_chart(px.line(sil, x="k", y="Inertia", markers=True, title="Elbow (inertia) by K"),
                       width="stretch")
    with t2:
        for pair in (("device_type", "ad_position"), ("time_of_day", "browsing_history")):
            cols = st.columns(2)
            for col, name in zip(cols, pair):
                g = f.groupby(name)["click"].agg(["mean", "size"]).reset_index()
                col.plotly_chart(px.bar(g, x=name, y="mean", hover_data=["size"],
                                        labels={"mean": "CTR"}, title=f"CTR by {name}"), width="stretch")
        g = f.dropna(subset=["age"]).assign(band=lambda x: (x.age // 10 * 10).astype(int))
        g = g.groupby("band")["click"].mean().reset_index()
        st.plotly_chart(px.bar(g, x="band", y="click", labels={"band": "Age band", "click": "CTR"},
                               title="CTR by age band"), width="stretch")
    with t3:
        st.markdown(f"Segments were fit on a random 70% of users and then applied to the other "
                    f"{hold['n_test']:,} users (30%). If CTR differences are real they should persist there.")
        tr, te = hold["ctr_train"], hold["ctr_test"]
        cmp = pd.DataFrame({"Segment": te.index, "Train CTR": tr.loc[te.index].values, "Held-out CTR": te.values})
        st.dataframe(cmp.style.format({"Train CTR": "{:.1%}", "Held-out CTR": "{:.1%}"}), hide_index=True,
                     width="stretch")
        st.caption("This dataset has a click rate far above real-world CTRs, so treat it as a teaching "
                   "sample; the notebook's autoencoder variant is not reproduced here.")
