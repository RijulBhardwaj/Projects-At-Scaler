import pandas as pd
import plotly.express as px
import streamlit as st

from lab import countries as cn
from lab.ui import insights_box, metric_cards, notebook_buttons, page_header

METHODS = ["K-Means", "Hierarchical (Ward)", "DBSCAN"]


@st.cache_data
def _load():
    return cn.load()


@st.cache_resource
def _prep():
    return cn.prepare(_load())


def render():
    df = _load()
    fit = _prep()
    page_header("countries")
    notebook_buttons("countries")
    with st.sidebar:
        st.header("Clustering")
        method = st.selectbox("Algorithm", METHODS)
        k = st.slider("Clusters (K)", 2, 10, fit.best_k, disabled=method == "DBSCAN",
                      help="Default = best silhouette on the PCA space.")
        st.header("Filters")
        feat = st.selectbox("Map / ranking variable", cn.FEATURES, index=cn.FEATURES.index("gdpp"),
                            format_func=lambda c: cn.LABELS[c])
    labels = cn.cluster(fit, method, k)
    names = cn.tier_names(df, labels)
    d = df.assign(cluster=labels)
    d["Group"] = d["cluster"].map(names)
    with st.sidebar:
        picked = st.multiselect("Show groups", sorted(d["Group"].unique()))
    f = d[d["Group"].isin(picked)] if picked else d

    mt = cn.metrics(fit.X_red, labels)
    metric_cards([("Countries shown", str(len(f))), ("Clusters", str(len(set(labels) - {-1}))),
                  ("PCA components", f"{fit.n_components} (90% variance)"),
                  ("Silhouette (in-sample)", f"{mt['Silhouette']:.2f}" if mt else "n/a")])
    insights_box(cn.insights(df, labels))

    t1, t2, t3 = st.tabs(["Map & groups", "Why scaling + PCA", "Algorithm comparison"])
    with t1:
        st.plotly_chart(px.choropleth(f, locations="country", locationmode="country names", color="Group",
                                      hover_name="country", hover_data={feat: True},
                                      title="Country groups"), width="stretch")
        prof = cn.profile(df, labels).rename(index=names).rename(columns=cn.LABELS)
        st.dataframe(prof, width="stretch")
        st.markdown("**Countries ranked on the selected variable**")
        asc = feat in ("life_expec", "income", "gdpp", "health", "exports")
        st.dataframe(f[["country", "Group", feat]].sort_values(feat, ascending=asc).head(15),
                     hide_index=True, width="stretch")
        st.caption("Clusters are descriptive groupings; the notebook leaves 'who needs aid' to judgement, "
                   "so the 'lowest GDP/cap' group is a shortlist, not a verdict.")
    with t2:
        share = cn.unscaled_variance_share(df)
        top2 = share.head(2)
        st.markdown(f"Without scaling, **{top2.index[0]}** and **{top2.index[1]}** account for "
                    f"**{top2.sum():.1%}** of the total raw variance, so distance-based clustering would "
                    "ignore life expectancy, mortality and the rest.")
        st.plotly_chart(px.bar(x=[cn.LABELS[i] for i in share.index], y=share.values,
                               labels={"x": "", "y": "Share of raw variance"},
                               title="Raw variance share by feature"), width="stretch")
        cum = pd.DataFrame({"Components": range(1, len(fit.explained) + 1),
                            "Cumulative explained variance": fit.explained.cumsum()})
        st.plotly_chart(px.line(cum, x="Components", y="Cumulative explained variance", markers=True,
                                title="PCA: cumulative explained variance"), width="stretch")
        st.plotly_chart(px.line(fit.sil_by_k, x="k", y="Silhouette", markers=True,
                                title="K-Means silhouette by K"), width="stretch")
    with t3:
        rows = []
        for m in METHODS:
            lab = cn.cluster(fit, m, k)
            r = cn.metrics(fit.X_red, lab)
            rows.append({"Algorithm": m, **(r or {"Clusters": len(set(lab) - {-1}),
                                                  "Noise points": int((lab == -1).sum())})})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("All indices are in-sample (clustering has no held-out set); higher Silhouette and "
                   "Calinski-Harabasz and lower Davies-Bouldin are better. DBSCAN (eps 1.2, min 5 as in the "
                   "notebook) may find a single cluster plus outliers, in which case indices are n/a.")
